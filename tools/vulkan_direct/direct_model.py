"""Bounded, standalone GGUF reader for the direct Qwen3-8B Q6_K worker."""

import math
import os
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path

_GGUF_SCALARS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    10: "Q",
    11: "q",
    12: "d",
}
_STRING = 8
_ARRAY = 9
_F32 = 0
_Q6_K = 14
_TYPE_BLOCK = {_F32: (1, 4), _Q6_K: (256, 210)}
_MAX_HEADER = 64 * 1024 * 1024
_MAX_STRING = 2 * 1024 * 1024
_MAX_ARRAY = 250_000
_MAX_ARRAY_ITEMS = 500_000
_VOCAB_SIZE = 151936
_ARCH_FIELDS = {
    "block_count": ("n_layer", 36),
    "context_length": ("n_ctx", 40960),
    "embedding_length": ("n_embd", 4096),
    "feed_forward_length": ("n_ff", 12288),
    "attention.head_count": ("n_head", 32),
    "attention.head_count_kv": ("n_head_kv", 8),
    "attention.key_length": ("head_dim", 128),
    "attention.value_length": ("value_dim", 128),
}
_QWEN_PRETOKENIZER = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class _Header:
    def __init__(self, stream, size):
        self.stream = stream
        self.limit = min(size, _MAX_HEADER)
        self.array_items = 0

    def read(self, length):
        if length > self.limit - self.stream.tell():
            raise ValueError("truncated or oversized GGUF header")
        data = self.stream.read(length)
        if len(data) != length:
            raise ValueError("truncated GGUF header")
        return data

    def unpack(self, fmt):
        spec = struct.Struct("<" + fmt)
        return spec.unpack(self.read(spec.size))[0]

    def string(self, limit=_MAX_STRING):
        length = self.unpack("Q")
        if length > limit:
            raise ValueError("oversized GGUF string")
        return self.read(length).decode("utf-8")

    def value(self, kind):
        if kind == _ARRAY:
            element = self.unpack("I")
            count = self.unpack("Q")
            self.array_items += count
            if (
                element == _ARRAY
                or count > _MAX_ARRAY
                or self.array_items > _MAX_ARRAY_ITEMS
            ):
                raise ValueError("unsupported GGUF metadata array")
            if element == _STRING:
                return element, [self.string() for _ in range(count)]
            if element == 7:
                data = self.read(count)
                if any(value > 1 for value in data):
                    raise ValueError("invalid GGUF boolean")
                return element, list(map(bool, data))
            fmt = _GGUF_SCALARS.get(element)
            if fmt is None:
                raise ValueError("invalid GGUF metadata type")
            data = self.read(struct.calcsize("<" + fmt) * count)
            return element, [value for (value,) in struct.iter_unpack("<" + fmt, data)]
        if kind == _STRING:
            return self.string()
        if kind == 7:
            value = self.unpack("B")
            if value > 1:
                raise ValueError("invalid GGUF boolean")
            return bool(value)
        fmt = _GGUF_SCALARS.get(kind)
        if fmt is None:
            raise ValueError("invalid GGUF metadata type")
        return self.unpack(fmt)


def _setting(metadata, key, kind, default=None):
    if key not in metadata and default is not None:
        return default
    entry = metadata.get(key)
    if entry is None or entry[0] != kind:
        raise ValueError(f"missing or invalid GGUF setting {key}")
    return entry[1]


def _config(metadata):
    if (
        _setting(metadata, "general.architecture", _STRING) != "qwen3"
        or _setting(metadata, "general.type", _STRING, "model") != "model"
        or _setting(metadata, "general.file_type", 4) != 18
        or _setting(metadata, "general.quantization_version", 4) != 2
        or any(key.startswith("split.") for key in metadata)
    ):
        raise ValueError("expected a single Qwen3-8B Q6_K model")
    config = {}
    for field_name, (name, expected) in _ARCH_FIELDS.items():
        value = _setting(metadata, "qwen3." + field_name, 4)
        if value != expected:
            raise ValueError(f"unsupported Qwen3-8B setting {field_name}")
        config[name] = value
    config.update(
        rope_dim=_setting(
            metadata, "qwen3.rope.dimension_count", 4, config["head_dim"]
        ),
        rope_base=_setting(metadata, "qwen3.rope.freq_base", 6),
        rms_eps=_setting(metadata, "qwen3.attention.layer_norm_rms_epsilon", 6),
        vocab_size=_VOCAB_SIZE,
    )
    if (
        config["rope_dim"] != config["head_dim"]
        or config["rope_base"] != 1_000_000.0
        or not math.isclose(config["rms_eps"], 1e-6, rel_tol=1e-7)
        or _setting(metadata, "qwen3.rope.scaling.type", _STRING, "none") != "none"
        or _setting(metadata, "qwen3.rope.scaling.factor", 6, 1.0) != 1.0
        or _setting(metadata, "qwen3.attention.sliding_window", 4, 0) != 0
    ):
        raise ValueError("unsupported Qwen3-8B attention settings")
    return config


def _expected_tensors(config):
    hidden = config["n_embd"]
    q_size = config["n_head"] * config["head_dim"]
    kv_size = config["n_head_kv"] * config["head_dim"]
    ffn = config["n_ff"]
    vocab = config["vocab_size"]
    expected = {
        "token_embd.weight": (_Q6_K, [hidden, vocab]),
        "output.weight": (_Q6_K, [hidden, vocab]),
        "output_norm.weight": (_F32, [hidden]),
    }
    layer = {
        "attn_q.weight": (_Q6_K, [hidden, q_size]),
        "attn_k.weight": (_Q6_K, [hidden, kv_size]),
        "attn_v.weight": (_Q6_K, [hidden, kv_size]),
        "attn_output.weight": (_Q6_K, [q_size, hidden]),
        "attn_q_norm.weight": (_F32, [config["head_dim"]]),
        "attn_k_norm.weight": (_F32, [config["head_dim"]]),
        "attn_norm.weight": (_F32, [hidden]),
        "ffn_norm.weight": (_F32, [hidden]),
        "ffn_gate.weight": (_Q6_K, [hidden, ffn]),
        "ffn_up.weight": (_Q6_K, [hidden, ffn]),
        "ffn_down.weight": (_Q6_K, [ffn, hidden]),
    }
    for index in range(config["n_layer"]):
        expected.update({f"blk.{index}.{name}": spec for name, spec in layer.items()})
    return expected


def _read_tensors(header, expected, count, alignment, file_size):
    if count != len(expected):
        raise ValueError("unexpected Qwen3-8B tensor count")
    tensors = {}
    for _ in range(count):
        name = header.string(255)
        rank = header.unpack("I")
        if not 1 <= rank <= 4:
            raise ValueError("invalid GGUF tensor rank")
        dims = [header.unpack("Q") for _ in range(rank)]
        kind = header.unpack("I")
        offset = header.unpack("Q")
        if name in tensors or expected.get(name) != (kind, dims):
            raise ValueError("duplicate or unexpected Qwen3-8B tensor")
        if offset % alignment:
            raise ValueError("unaligned GGUF tensor")
        block, stride = _TYPE_BLOCK[kind]
        if not all(dims) or dims[0] % block:
            raise ValueError("invalid GGUF quantized row width")
        size = math.prod(dims) // block * stride
        tensors[name] = (offset, size, kind, dims)

    data_start = (header.stream.tell() + alignment - 1) // alignment * alignment
    result = {}
    previous_end = data_start
    for name, (offset, size, kind, dims) in sorted(
        tensors.items(), key=lambda item: item[1][0]
    ):
        start = data_start + offset
        if start < previous_end or start + size > file_size:
            raise ValueError("overlapping or out-of-bounds GGUF tensor")
        result[name] = (start, size, kind, dims)
        previous_end = start + size
    return result


def _tokenizer(metadata):
    prefix = "tokenizer.ggml."
    if (
        _setting(metadata, prefix + "model", _STRING) != "gpt2"
        or _setting(metadata, prefix + "pre", _STRING) != "qwen2"
        or _setting(metadata, prefix + "add_bos_token", 7, False)
        or _setting(metadata, prefix + "add_eos_token", 7, False)
    ):
        raise ValueError("unsupported Qwen3-8B tokenizer")
    string_type, tokens = _setting(metadata, prefix + "tokens", _ARRAY)
    token_type, types = _setting(metadata, prefix + "token_type", _ARRAY)
    merge_type, merge_lines = _setting(metadata, prefix + "merges", _ARRAY)
    if (
        (string_type, token_type, merge_type) != (_STRING, 5, _STRING)
        or len(tokens) != _VOCAB_SIZE
        or len(set(tokens)) != len(tokens)
        or "" in tokens
        or len(types) != len(tokens)
        or not set(types) <= {1, 3, 4, 5}
        or not merge_lines
    ):
        raise ValueError("invalid Qwen3-8B tokenizer tables")
    vocab = {token: index for index, token in enumerate(tokens)}
    eog_tokens = (
        "<|endoftext|>",
        "<|im_end|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
    )
    eos = _setting(metadata, prefix + "eos_token_id", 4)
    if any(token not in vocab for token in eog_tokens) or eos != vocab["<|im_end|>"]:
        raise ValueError("invalid Qwen3-8B stop tokens")
    eog = {vocab[token] for token in eog_tokens}
    merges = []
    for entry in merge_lines:
        pair = entry.split(" ")
        if len(pair) != 2 or not all(token in vocab for token in pair):
            raise ValueError("invalid Qwen3-8B BPE merge")
        left, right = pair
        if left + right not in vocab:
            raise ValueError("unknown Qwen3-8B BPE merge result")
        merges.append((left, right))
    if len(set(merges)) != len(merges):
        raise ValueError("duplicate Qwen3-8B BPE merge")

    try:
        from tokenizers import (
            AddedToken,
            Regex,
            Tokenizer,
            decoders,
            models,
            pre_tokenizers,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "tokenizers":
            raise
        return None, eog

    alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    if not all(token in vocab and types[vocab[token]] == 1 for token in alphabet):
        raise ValueError("incomplete Qwen3-8B byte alphabet")
    try:
        tokenizer = Tokenizer(models.BPE(vocab, merges))
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(_QWEN_PRETOKENIZER), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        tokenizer.decoder = decoders.ByteLevel()
        # Match plain-text input on the reference. User-defined markers are
        # atomic, while callers supply control markers explicitly as raw IDs.
        tokenizer.add_tokens(
            [
                AddedToken(token, normalized=False)
                for index, token in enumerate(tokens)
                if types[index] == 4 and index not in eog
            ]
        )
    except Exception as exc:
        raise ValueError("invalid Qwen3-8B byte-level tokenizer") from exc
    return tokenizer, eog


@dataclass
class DirectModel:
    path: Path
    tensors: dict[str, tuple[int, int, int, list[int]]]
    config: dict[str, int | float]
    eog: set[int]
    _tokenizer: object = field(repr=False)

    def validate_ids(self, ids):
        ids = list(ids)
        if any(
            type(token) is not int or not 0 <= token < self.config["vocab_size"]
            for token in ids
        ):
            raise ValueError("raw token ID outside the Qwen3-8B vocabulary")
        return ids

    def encode(self, text):
        """Encode plain text; callers can supply preframed prompts as raw IDs."""
        return self._text_tokenizer().encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        """Decode IDs together, preserving their text and multibyte boundaries."""
        return self._text_tokenizer().decode(
            self.validate_ids(ids), skip_special_tokens=False
        )

    def _text_tokenizer(self):
        if self._tokenizer is None:
            raise RuntimeError(
                "direct Qwen3 text requires the optional tokenizers package"
            )
        return self._tokenizer


def load(path):
    """Read the supported model header and byte ranges without mapping its weights."""
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected a regular GGUF file")
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular GGUF file")
        header = _Header(stream, info.st_size)
        if header.read(4) != b"GGUF" or header.unpack("I") not in (2, 3):
            raise ValueError("expected little-endian GGUF v2 or v3")
        tensor_count = header.unpack("Q")
        metadata_count = header.unpack("Q")
        if not 1 <= metadata_count <= 256:
            raise ValueError("unsupported GGUF metadata count")
        metadata = {}
        for _ in range(metadata_count):
            key = header.string(255)
            if not key or key in metadata:
                raise ValueError("empty or duplicate GGUF metadata key")
            kind = header.unpack("I")
            metadata[key] = kind, header.value(kind)
        config = _config(metadata)
        alignment = _setting(metadata, "general.alignment", 4, 32)
        if not 32 <= alignment <= 4096 or alignment & (alignment - 1):
            raise ValueError("invalid GGUF tensor alignment")
        tensors = _read_tensors(
            header, _expected_tensors(config), tensor_count, alignment, info.st_size
        )
    tokenizer, eog = _tokenizer(metadata)
    return DirectModel(path, tensors, config, eog, tokenizer)
