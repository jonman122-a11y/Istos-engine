"""Driver-free verification of the standalone backend wire format and CLI."""

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import VARIANTS, _options, direct, direct_model, generate, inspect_model
from .__main__ import parser
from . import run


class DirectTests(unittest.TestCase):
    def test_band_dispatch_visits_each_feed_forward_tile_once(self):
        for rows in (1024, 4096, 12288):
            for count in (16, 31, 64, 65, 128, 129, 191, 192):
                panels = (count + 63) // 64
                expected = {(i, j) for i in range(rows // 64) for j in range(panels)}
                for width in (1, 8):
                    actual = [(x + width * z, y) for z in range(rows // (64 * width))
                              for y in range(panels) for x in range(width)]
                    self.assertEqual(set(actual), expected)
                    self.assertEqual(len(actual), len(expected))

    def test_fused_prompt_pairs_gate_and_up_at_same_column(self):
        # Two 16-column accumulators form one 16-column product per subgroup.
        for n in (16, 17, 63, 64, 65, 128, 129, 191, 192):
            visited = set()
            for panel in range((n + 63) // 64):
                for subgroup in range(8):
                    token = panel * 64 + (subgroup // 2) * 16
                    if token >= n:
                        continue
                    row = (subgroup % 2) * 16
                    self.assertEqual(row, (row + 32) & 31)
                    self.assertLessEqual(token + 16, ((n + 63) // 64) * 64)
                    for i in range(token, min(n, token + 16)):
                        for j in range(row, row + 16):
                            self.assertNotIn((i, j), visited)
                            visited.add((i, j))
            self.assertEqual(len(visited), n * 32)

    def test_joint_query_key_launch_stops_before_value_projection(self):
        groups = (4096 + 1024) // 2
        self.assertEqual(groups, 2560)
        roles = [("q", i) if i < 4096 else ("k", i - 4096) for i in range(2 * groups)]
        self.assertEqual(roles[4095:4097], [("q", 4095), ("k", 0)])
        self.assertEqual(roles[-1], ("k", 1023))

    def test_q6_bit_expansion_preserves_all_signed_codes(self):
        for shift in (0, 2, 4, 6):
            for start in range(64):
                codes = [(start + delta) % 64 for delta in (0, 11, 31, 51)]
                low = sum(((x & 15) | 0xf0) << (8*i) for i, x in enumerate(codes))
                high = sum((((x >> 4) << shift) | (255 ^ (3 << shift))) << (8*i)
                           for i, x in enumerate(codes))
                u = (low & 0x0f0f0f0f) | (((high >> shift) & 0x03030303) << 4)
                words = [0x4b000000 | ((u >> (8*i)) & 63) for i in range(4)]
                floats = struct.unpack("<4f", struct.pack("<4I", *words))
                pairs = [0x64006400 | ((u >> k) & 0x003f003f) for k in (0, 8)]
                a, c, b, d = struct.unpack("<4e", struct.pack("<2I", *pairs))
                self.assertEqual([x - 8388640 for x in floats], [x - 32 for x in codes])
                self.assertEqual([x - 1056 for x in (a, b, c, d)], [x - 32 for x in codes])

    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.path = self.root / "check.gguf"
        self.path.touch()
        self.exe = self.root / (
            "istos-direct.exe" if os.name == "nt" else "istos-direct"
        )
        self.exe.touch()
        names = ["token_embd.weight", "output.weight", "output_norm.weight"]
        names.extend(
            f"blk.{i}.{field}.weight" for i in range(36) for field in direct._FIELDS
        )
        self.model = direct_model.DirectModel(
            self.path,
            {k: (32 * (n + 1), 0, 0, []) for n, k in enumerate(names)},
            {"vocab_size": 151936},
            {9},
            None,
        )
        self.args = _options(self.path, binary=self.exe, context=1024, steps=2, reserve_mib=2048)
        self.args.ids = [1, 2]
        self.enterContext(patch.object(direct_model, "load", return_value=self.model))
        self.result = {
            "api": "direct",
            "device": "fixture",
            "allocated_bytes": 128,
            "free_before": 8 << 30,
            "timestamps": True,
            "load_ms": 75,
            "variants": {
                "adaptive": {
                    "greedy": {
                        "prefill_ms": 15,
                        "decode_ms": 10,
                        "predictions": [2, 9],
                        "finish": "eog",
                    },
                    "profile_ms": {},
                }
            },
        }

    def test_check_uses_no_device_or_library(self):
        self.args.check = True
        with patch.object(direct, "_invoke", side_effect=AssertionError):
            report = inspect_model(self.path, binary=self.exe)
        self.assertFalse(report["verified_inference"])
        self.assertEqual(report["missing_for_gpu"], [])
        self.assertFalse(report["text_tokenizer"])

    def test_cli_preserves_raw_ids_and_order(self):
        with patch.object(direct, "_invoke", return_value=self.result) as invoke:
            report = direct.run(self.args)
        self.assertEqual(report["ids"], [2, 9])
        self.assertIsNone(report["text"])
        self.assertEqual(report["decode_tokens_per_second"], 100)
        self.assertIsNone(report["kernel_dispatches"])
        header, path, wire = invoke.call_args.args[1].decode().splitlines()
        self.assertEqual((header, Path(path)), ("FVD1", self.path))
        self.assertEqual(
            list(map(int, wire.split()))[:13],
            [0, 2048, 1024, 2, 2, 0, 0, 1, 7, 1, 2, 1, 9],
        )
        self.assertEqual(
            list(map(int, wire.split()))[13:], list(range(32, 400 * 32, 32))
        )

    def test_native_dispatches_are_distinct_from_supported_features(self):
        self.result["int_matrix_width"] = 16
        self.result["packed_dot_accelerated"] = True
        evidence = {"prefill": {"tile": 252}, "decode": {"wide": 265}}
        self.result["variants"]["adaptive"]["greedy"]["kernel_dispatches"] = evidence
        with patch.object(direct, "_invoke", return_value=self.result):
            report = direct.run(self.args)
        self.assertEqual(report["kernel_dispatches"], evidence)
        self.assertEqual(report["greedy_selection"], "cpu")
        self.assertEqual(report["int_matrix_width"], 16)

    def test_experimental_cli_maps_to_native_shader_indices(self):
        arm = self.result["variants"].pop("adaptive")
        for name in VARIANTS:
            native = direct._VARIANTS.index(name)
            with self.subTest(name=name):
                args = parser().parse_args([
                    str(self.path), "--binary", str(self.exe), "--ids", "1", "2",
                    "--steps", "2", "--variant", name,
                ])
                arm["layout_ms"] = 8.25 if name in ("planes", "combined") else 0
                self.result["variants"] = {name: arm}
                with patch.object(direct, "_invoke", return_value=self.result) as call:
                    result = run(args)
                self.assertEqual(result["variant"], name)
                self.assertEqual(result["layout_ms"], arm["layout_ms"])
                wire = call.call_args.args[1].decode().splitlines()[2]
                self.assertEqual(int(wire.split()[8]), native)

    def test_multi_arm_wire_limit_is_benchmark_only(self):
        def packet(count, bench):
            return direct._request(
                self.model, [1] * 256, direct._VARIANTS[:count],
                index=0, reserve=2560, ctx=512, steps=64, bench=bench, profile=True,
            )

        wire = packet(12, True).decode().splitlines()[2].split()
        self.assertEqual(list(map(int, wire[7:20])), [12, *range(12)])
        for count, bench in ((13, True), (2, False), (0, True)):
            with self.assertRaises(ValueError):
                packet(count, bench)

    def test_benchmark_replay_crossing_needs_room_before_launch(self):
        def packet(name, ctx, bench=True):
            return direct._request(
                self.model, [1] * (256 if bench else 192), [name],
                index=0, reserve=2560, ctx=ctx, steps=64, bench=bench, profile=True,
            )

        for name in direct._DYNAMIC_STEPS:
            for ctx in (256, 257):
                with self.assertRaises(ValueError):
                    packet(name, ctx)
                packet(name, ctx, False)
            packet(name, 258)
        packet("rowrms", 256)
        packet("local", 256)

    def test_refuses_invalid_worker_streams(self):
        sample = self.result["variants"]["adaptive"]["greedy"]
        for ids in ([2], [9, 9], [-1, 9], [0, 151936], [1, 1]):
            sample["predictions"] = ids
            with (
                patch.object(direct, "_invoke", return_value=self.result),
                self.assertRaises(ValueError),
            ):
                direct.run(self.args)

    def test_context_and_placement_limits(self):
        with patch.object(direct, "_invoke", side_effect=AssertionError):
            self.args.cap_mib = 1
            with self.assertRaises(ValueError):
                direct.run(self.args)
            self.args.cap_mib = 0
            self.args.ids = [1] * 1024
            with self.assertRaises(ValueError):
                direct.run(self.args)
            with self.assertRaises(ValueError):
                generate(self.path, ids=[3], binary=self.exe, variant="unsupported")
            with self.assertRaises(ValueError):
                generate(self.path, "x", ids=[3], binary=self.exe)

    def test_callable_and_cli_input_bounds(self):
        with patch.object(direct, "_invoke", return_value=self.result):
            response = generate(self.path, ids=[1, 2], binary=self.exe, steps=2)
        self.assertTrue(response["verified_inference"])
        for opts in ({"context": 127}, {"context": 4097}, {"reserve_mib": -1}, {"steps": 257},
                     {"steps": True}, {"timeout": float("inf")}, {"gpu_index": -1}):
            with self.assertRaises(ValueError):
                _options(self.path, **opts)

    def test_wire_names_match_cpp(self):
        import re
        source = Path(__file__).resolve().parents[2] / "src/vulkan_direct/direct.cpp"
        cpp = source.read_text(encoding="utf-8")
        table = cpp.split("labels[]={", 1)[1].split("};", 1)[0]
        self.assertEqual(tuple(re.findall(r'"([a-z0-9_]+)"', table)), direct._VARIANTS)
        self.assertIn(f"U v=U(number(0,{len(direct._VARIANTS)-1}))", cpp)

    def test_worker_error_redaction(self):
        for data, message in (
            (b"bad", "direct_worker_failed"),
            (b'{"error":"bad data!"}', "direct_worker_failed"),
            (b'{"error":"device_budget"}', "device_budget"),
        ):
            run = Mock(return_value=SimpleNamespace(stdout=data, returncode=1))
            with self.assertRaisesRegex(RuntimeError, message):
                direct._invoke(self.exe, b"fixture", runner=run)

    def test_supervised_benchmark_carries_trim_record(self):
        runner = Mock(
            return_value=SimpleNamespace(
                stdout=json.dumps(self.result).encode(),
                returncode=0,
                trim_stats={"status": "active"},
            )
        )
        r = direct.benchmark(
            self.exe,
            self.path,
            list(range(256)),
            ["adaptive"],
            runner=runner,
            env={},
            timeout=15,
        )
        self.assertEqual(r["ram_trim"], {"status": "active"})
        self.assertEqual(runner.call_args.kwargs["timeout"], 15)
        wire = runner.call_args.kwargs["input"].decode().splitlines()[2]
        self.assertEqual(wire.split()[:7], ["0", "2560", "512", "192", "64", "1", "1"])
