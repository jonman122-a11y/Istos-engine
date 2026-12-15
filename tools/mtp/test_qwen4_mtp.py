import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import qwen4_mtp_fetch as fetch
import qwen4_mtp_rt as rt


class RangeTests(unittest.TestCase):
    def test_range_checks_before_body_and_bounds_read(self):
        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 9-12/90"}

            def read(self, limit):
                self.limit = limit
                return super().read(limit)

        for payload, expected in [(b"ABCD", True), (b"ABCDE", False), (b"ABC", False)]:
            response = Response(payload)
            with patch.object(fetch.urllib.request, "urlopen", return_value=response) as open_range:
                if expected:
                    self.assertEqual(fetch.get("https://example.invalid", 9, 12, retries=1), payload)
                else:
                    with self.assertRaises(RuntimeError):
                        fetch.get("https://example.invalid", 9, 12, retries=1)
            self.assertEqual(response.limit, 5)
            request = open_range.call_args.args[0]
            self.assertEqual(request.headers["Range"], "bytes=9-12")

        for status, content_range in [(200, "bytes 9-12/90"), (206, "bytes 9-12/12"), (206, "bytes 8-12/90")]:
            response = Response(b"ABCD")
            response.status = status
            response.headers = {"Content-Range": content_range}
            with patch.object(fetch.urllib.request, "urlopen", return_value=response):
                with self.assertRaises(RuntimeError):
                    fetch.get("https://example.invalid", 9, 12, retries=1)
            self.assertFalse(hasattr(response, "limit"))

    def test_oversized_header_is_rejected_before_followup_range(self):
        with patch.object(fetch, "get", return_value=struct.pack("<Q", fetch.MAX_HEADER + 1)) as get:
            with self.assertRaisesRegex(ValueError, "header exceeds"):
                fetch.header("https://example.invalid")
        self.assertEqual(get.call_count, 1)

    def test_inventory_rejects_path_escape_and_overlapping_tensors(self):
        fields = {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}
        for entries, message in (
            ({"mtp.x/../../outside": fields}, "tensor name"),
            ({"mtp.x": fields, "mtp.y": fields}, "overlapping"),
            ({"mtp.x": dict(fields, data_offsets=[0, 8])}, "byte range"),
        ):
            with patch.object(fetch, "header", return_value=(entries, 100)):
                with self.assertRaisesRegex(ValueError, message):
                    fetch.inventory(fetch.REVISION)
        with patch.object(fetch, "header") as header:
            with self.assertRaisesRegex(ValueError, "revision"):
                fetch.inventory("../../outside")
            header.assert_not_called()

    def test_resume_does_not_skip_corruption_or_commit_failed_fetch(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            entry = {"dtype": "BF16", "shape": [3], "shard": 31, "range": [90, 95], "revision": fetch.REVISION}
            path = root / "mtp.sample.bin"
            with patch.object(fetch, "inventory", return_value={"mtp.sample": entry}), patch.object(fetch, "CHUNK_SIZE", 3):
                with patch.object(fetch, "get", side_effect=[b"abc", b"def"]) as get:
                    fetch.fetch(root, fetch.REVISION)
                    self.assertEqual([(c.args[1], c.args[2]) for c in get.call_args_list], [(90, 92), (93, 95)])
                with patch.object(fetch, "get") as get:
                    fetch.fetch(root, fetch.REVISION)
                    get.assert_not_called()
                path.write_bytes(b"broken")
                with patch.object(fetch, "get", side_effect=[b"abc", RuntimeError("short read")]):
                    with self.assertRaisesRegex(RuntimeError, "short read"):
                        fetch.fetch(root, fetch.REVISION)
                self.assertEqual(path.read_bytes(), b"broken")
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["manifest.json", path.name])
                with patch.object(fetch, "get", side_effect=[b"abc", b"def"]):
                    fetch.fetch(root, fetch.REVISION)
            self.assertEqual(path.read_bytes(), b"abcdef")
            manifest = fetch.load_manifest(root)
            self.assertEqual(manifest["mtp.sample"]["sha256"], hashlib.sha256(b"abcdef").hexdigest())

    def test_manifest_size_and_duplicate_fields_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "manifest.json"
            for raw, message in (
                (b" " * (fetch.MAX_MANIFEST + 1), "byte limit"),
                (b'{"mtp.x": 1, "mtp.x": 2}', "duplicate"),
            ):
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, message):
                    fetch.load_manifest(root)


class RuntimeTests(unittest.TestCase):
    def make_fixture(self, root: Path) -> Path:
        root.mkdir()
        tensors = {
            "mtp." + name: ([32] if kind == "norm" else [1, 32])
            for name, kind in rt.HF_DENSE
        }
        tensors.update({
            "mtp.layers.0.mlp.experts.gate_up_proj": [1, 128, 64],
            "mtp.layers.0.mlp.experts.down_proj": [1, 64, 64],
            **{f"mtp.layers.0.self_attn.indexer.extra_{i}": [1] for i in range(3)},
        })
        manifest = {}
        start = 4096
        for name, shape in tensors.items():
            data = bytes(2 * int(np.prod(shape)))
            (root / (name + ".bin")).write_bytes(data)
            end = start + len(data)
            manifest[name] = {
                "dtype": "BF16", "shape": shape, "shard": 31, "range": [start, end - 1],
                "revision": fetch.REVISION, "sha256": hashlib.sha256(data).hexdigest(),
            }
            start = end
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        vocab = root.parent / "vocab.bin"
        vocab.write_bytes(struct.pack("<ii", 2, 7))
        return vocab

    def test_hf_build_checks_tensors_and_writes_runtime_without_gguf(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "tensors"
            vocab = self.make_fixture(source)
            out = root / "output"
            args = ["qwen4_mtp_rt.py", "--hf", str(source), "--out", str(out), "--draft-vocab", str(vocab)]
            with patch.object(sys, "argv", args), patch.dict(sys.modules, {"gguf": None}):
                self.assertEqual(rt.main(), 0)
            self.assertEqual((out / "draft_vocab.bin").read_bytes(), vocab.read_bytes())
            self.assertEqual((out / "experts.bin").stat().st_size, 3 * 64 * 18)
            dense = (out / "dense.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(dense), len(rt.HF_DENSE))
            norm_line = next(line for line in dense if line.startswith("pre_fc_norm_hidden.weight "))
            _, kind, rows, cols, offset, size = norm_line.split()
            self.assertEqual((kind, rows, cols, size), ("f32", "1", "32", "128"))
            self.assertEqual(struct.unpack_from("<f", (out / "dense.bin").read_bytes(), int(offset)), (1.0,))

            name = "mtp.layers.0.mlp.experts.down_proj"
            path = source / (name + ".bin")
            path.write_bytes(b"\1" + path.read_bytes()[1:])
            args[args.index("--out") + 1] = str(root / "rejected")
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as caught:
                    rt.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("SHA-256 mismatch", err.getvalue())
            self.assertFalse((root / "rejected").exists())

    def test_draft_vocab_must_be_explicit_and_contain_valid_unique_ids(self):
        with patch.object(sys, "argv", ["qwen4_mtp_rt.py", "--gguf", "unused", "--out", "unused"]), (
            contextlib.redirect_stderr(io.StringIO())
        ):
            with self.assertRaises(SystemExit) as caught:
                rt.main()
        self.assertEqual(caught.exception.code, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.bin"
            for data in (b"", b"\x00", struct.pack("<i", -1), struct.pack("<i", rt.VOCAB_SIZE), struct.pack("<ii", 1, 1)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    rt.read_draft_vocab(path)


if __name__ == "__main__":
    unittest.main()
