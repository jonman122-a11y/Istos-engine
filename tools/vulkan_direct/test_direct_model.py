"""Synthetic GGUF and tokenizer checks for the direct Qwen3 model loader."""

import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import direct_model


def _string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _metadata(key, tag, raw):
    return _string(key) + struct.pack("<I", tag) + raw


def _tensor(name, shape, kind, offset):
    return _string(name) + struct.pack(
        f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset
    )


def _architecture():
    strings = [_metadata("general.architecture", 8, _string("qwen3"))]
    ints = {
        f"qwen3.{key}": value for key, (_, value) in direct_model._ARCH_FIELDS.items()
    }
    ints.update({"general.file_type": 18, "general.quantization_version": 2})
    shapes = [
        _metadata(key, 4, struct.pack("<I", value)) for key, value in ints.items()
    ]
    floats = [
        _metadata("qwen3.rope.freq_base", 6, struct.pack("<f", 1_000_000.0)),
        _metadata("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
    ]
    return strings + shapes + floats


class GGUFTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / "fixture.gguf"
        self.metadata = _architecture()
        self.tensors = [_tensor("one", [256, 1], 14, 0), _tensor("two", [2], 0, 224)]
        self.enterContext(
            patch.object(
                direct_model,
                "_expected_tensors",
                return_value={
                    "one": (14, [256, 1]),
                    "two": (0, [2]),
                },
            )
        )
        self.tokenizer = self.enterContext(
            patch.object(direct_model, "_tokenizer", return_value=(None, {42}))
        )

    def write(self, payload=232, version=3):
        header = struct.pack(
            "<4sIQQ", b"GGUF", version, len(self.tensors), len(self.metadata)
        )
        header += b"".join(self.metadata + self.tensors)
        data_start = (len(header) + 31) // 32 * 32
        self.path.write_bytes(header.ljust(data_start + payload, b"\0"))
        return data_start

    def test_load_reads_absolute_ranges_for_each_type(self):
        start = self.write()
        model = direct_model.load(self.path)
        self.assertEqual(model.config["head_dim"], 128)
        self.assertEqual(
            model.tensors,
            {
                "one": (start, 210, 14, [256, 1]),
                "two": (start + 224, 8, 0, [2]),
            },
        )
        self.assertEqual(model.eog, {42})
        self.assertEqual(model.validate_ids(iter([0, 151935])), [0, 151935])
        for invalid in (151936, -1, True, "8"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                model.validate_ids([invalid])
        with self.assertRaisesRegex(RuntimeError, "optional tokenizers"):
            model.encode("a")

    def test_rejects_tensor_aliases_bad_shapes_and_truncation(self):
        for entry, payload, message in (
            (_tensor("two", [2], 0, 192), 232, "overlapping"),
            (_tensor("two", [2], 0, 225), 233, "unaligned"),
            (_tensor("one", [256, 1], 14, 224), 434, "duplicate"),
            (_tensor("two", [1, 2], 0, 224), 232, "unexpected"),
            (_tensor("two", [2], 1, 224), 232, "unexpected"),
            (_tensor("two", [2], 0, 224), 231, "out-of-bounds"),
        ):
            self.tensors[1] = entry
            self.write(payload)
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                direct_model.load(self.path)
        self.tokenizer.assert_not_called()

    def test_rejects_wrong_model_split_and_invalid_metadata(self):
        for entry, message in (
            (_metadata("general.architecture", 8, _string("qwen3")), "duplicate"),
            (_metadata("general.alignment", 4, struct.pack("<I", 33)), "alignment"),
            (_metadata("bad.boolean", 7, b"\x02"), "boolean"),
            (_metadata("bad.array", 9, struct.pack("<IQ", 8, 2**63)), "array"),
            (_metadata("bad.type", 42, b""), "metadata type"),
            (_metadata("split.count", 4, struct.pack("<I", 2)), "single Qwen3"),
        ):
            self.metadata.append(entry)
            self.write()
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                direct_model.load(self.path)
            self.metadata.pop()
        self.metadata[0] = _metadata("general.architecture", 8, _string("qwen2"))
        self.write()
        with self.assertRaisesRegex(ValueError, "Qwen3-8B"):
            direct_model.load(self.path)
        self.tokenizer.assert_not_called()

    def test_refuses_truncated_header_and_unknown_version(self):
        self.path.write_bytes(b"GGUF\x03")
        with self.assertRaisesRegex(ValueError, "truncated"):
            direct_model.load(self.path)
        self.write(version=7)
        with self.assertRaisesRegex(ValueError, "GGUF v2 or v3"):
            direct_model.load(self.path)
        self.tokenizer.assert_not_called()


@unittest.skipUnless(
    importlib.util.find_spec("tokenizers"), "optional tokenizers package"
)
class TokenizerTests(unittest.TestCase):
    def setUp(self):
        from tokenizers.pre_tokenizers import ByteLevel

        control = [
            "<|endoftext|>",
            "<|im_end|>",
            "<|fim_pad|>",
            "<|repo_name|>",
            "<|file_sep|>",
        ]
        tokens = sorted(ByteLevel.alphabet()) + ["ab", "<think>"] + control
        self.vocab = {token: index for index, token in enumerate(tokens)}
        self.prefix = "tokenizer.ggml."
        self.metadata = {
            self.prefix + name: entry
            for name, entry in {
                "model": (8, "gpt2"),
                "pre": (8, "qwen2"),
                "tokens": (9, (8, tokens)),
                "token_type": (9, (5, [1] * 257 + [4] + [3] * len(control))),
                "merges": (9, (8, ["a b"])),
                "eos_token_id": (4, self.vocab["<|im_end|>"]),
            }.items()
        }
        self.enterContext(patch.object(direct_model, "_VOCAB_SIZE", len(tokens)))

    def test_merges_bytes_and_can_render_explicit_control_ids(self):
        tokenizer, eog = direct_model._tokenizer(self.metadata)
        model = direct_model.DirectModel(
            Path("model.gguf"), {}, {"vocab_size": len(self.vocab)}, eog, tokenizer
        )
        self.assertEqual(
            model.encode("ab<think>"), [self.vocab["ab"], self.vocab["<think>"]]
        )
        control = self.vocab["<|im_end|>"]
        self.assertNotIn(control, model.encode("<|im_end|>"))
        self.assertIn(control, model.eog)
        self.assertEqual(model.decode([control]), "<|im_end|>")
        text = "I'm\r\n counting 12 cafés 😊  \n"
        self.assertEqual(model.decode(model.encode(text)), text)

    def test_optional_dependency_keeps_stop_ids_available(self):
        with patch.dict(sys.modules, {"tokenizers": None}):
            tokenizer, eog = direct_model._tokenizer(self.metadata)
        self.assertIsNone(tokenizer)
        self.assertIn(self.vocab["<|im_end|>"], eog)

    def test_bad_merge_fails_closed(self):
        self.metadata[self.prefix + "merges"] = 9, (8, ["a b", "a b"])
        with self.assertRaisesRegex(ValueError, "duplicate.*merge"):
            direct_model._tokenizer(self.metadata)
