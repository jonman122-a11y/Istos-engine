"""The pack's byte-level BPE tokenizer (pack `tokenizer/` directory).

The pack ships the vocabulary (vocab.json), the merge list (merges.txt), the GGUF token types (token_type.json) and
a small manifest (tokenizer.json) that names the pre-tokenizer pattern. The BPE merges themselves run in the
`tokenizers` library; the pre-tokenizer split, the byte mapping and the special-token handling are done here:

* GGUF type 4 (user defined: <think>, <tool_call>, ...) are matched as single tokens always;
* GGUF type 3 (control: <|im_start|>, <|im_end|>, ...) only when `parse_special` is set;
* `plain` spans of the text are ordinary text even where they spell a special token (a quoted </think>).
"""
from __future__ import annotations

import codecs
import json
import os
import threading
from pathlib import Path

import regex
from tokenizers import Tokenizer as _HFTokenizer
from tokenizers import models as _hf_models

# Preload numpy at import time (main thread) so tokenizers.encode_batch never triggers a
# first-time DLL load of numpy/OpenBLAS from a background worker while other threads spawn
# (Windows DLL loader-lock + GIL deadlock).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    import numpy as _preload_numpy  # noqa: F401
except ImportError:
    pass


def _byte_alphabet() -> dict[int, str]:
    """GPT-2 byte-level alphabet: printable bytes stand for themselves, the other 68 move to 256 + n."""
    keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    table = {b: chr(b) for b in keep}
    extra = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + extra)
            extra += 1
    return table


BYTE_CHARS = _byte_alphabet()
CHAR_BYTES = {c: b for b, c in BYTE_CHARS.items()}
_TRANSLATE = [BYTE_CHARS[b] for b in range(256)]

CONTROL, USER_DEFINED = 3, 4


class Tokenizer:
    PIECE_CACHE_MAX = 200_000

    def __init__(self, directory: str | Path):
        d = Path(directory)
        manifest = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        if manifest.get("model") != "gpt2":
            raise ValueError(f"{d}: expected a byte-level BPE tokenizer, got {manifest.get('model')!r}")
        vocab: dict[str, int] = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        merges = [line for line in (d / "merges.txt").read_text(encoding="utf-8").split("\n") if line]
        types = json.loads((d / "token_type.json").read_text(encoding="utf-8"))
        self.vocab_size = len(vocab)
        self.pieces: list[str] = [""] * len(vocab)
        for text, i in vocab.items():
            self.pieces[i] = text
        self.tokens = self.pieces                      # the name other code knows (vocabulary size checks)
        pairs = []
        for line in merges:
            left, sep, right = line.partition(" ")
            if not sep or " " in right:
                raise ValueError(f"{d / 'merges.txt'}: not a merge pair: {line!r}")
            pairs.append((left, right))
        self._bpe = _HFTokenizer(_hf_models.BPE(vocab=vocab, merges=pairs))
        self._split = regex.compile(manifest["pre_pattern"])
        self.special: dict[str, int] = {}
        always, controls = [], []
        for i, kind in enumerate(types):
            if kind in (CONTROL, USER_DEFINED):
                self.special[self.pieces[i]] = i
                (always if kind == USER_DEFINED else controls).append(self.pieces[i])
        self.control_tokens = controls                 # the CONTROL literals, in id order
        self._re_always = self._alternation(always)
        self._re_all = self._alternation(list(self.special))
        self._cache: dict[str, list[int]] = {}
        self._cache_lock = threading.Lock()
        self._bytes: dict[int, bytes] = {}

    @staticmethod
    def _alternation(literals):
        if not literals:
            return None
        ordered = sorted(literals, key=len, reverse=True)
        return regex.compile("|".join(regex.escape(s) for s in ordered))

    # ---------------------------------------------------------------- encode
    def _plain(self, text: str) -> list[int]:
        if not text:
            return []
        words = self._split.findall(text)
        cache = self._cache
        missing = [w for w in dict.fromkeys(words) if w not in cache]
        if missing:
            mapped = ["".join(_TRANSLATE[b] for b in w.encode("utf-8")) for w in missing]
            enc = self._bpe.encode_batch([[m] for m in mapped], is_pretokenized=True, add_special_tokens=False)
            with self._cache_lock:
                if len(cache) + len(missing) > self.PIECE_CACHE_MAX:
                    cache.clear()
                for w, e in zip(missing, enc):
                    cache[w] = e.ids
            got = {w: e.ids for w, e in zip(missing, enc)}
        else:
            got = {}
        out: list[int] = []
        for w in words:
            ids = got.get(w)
            if ids is None:
                ids = cache.get(w)
                if ids is None:                       # evicted between the lookups: encode it alone
                    ids = self._plain_word(w)
            out.extend(ids)
        return out

    def _plain_word(self, w: str) -> list[int]:
        mapped = "".join(_TRANSLATE[b] for b in w.encode("utf-8"))
        return self._bpe.encode([mapped], is_pretokenized=True, add_special_tokens=False).ids

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        pattern = self._re_all if parse_special else self._re_always
        if pattern is None:
            return self._plain(text)
        spans = sorted(plain) if plain else []
        out: list[int] = []
        last = 0
        k, reach = 0, 0
        for m in pattern.finditer(text):
            start = m.start()
            while k < len(spans) and spans[k][0] <= start:
                reach = max(reach, spans[k][1])
                k += 1
            if start < reach:
                continue                              # inside a plain span: it is text
            out.extend(self._plain(text[last:start]))
            out.append(self.special[m.group(0)])
            last = m.end()
        out.extend(self._plain(text[last:]))
        return out

    # ---------------------------------------------------------------- decode
    def token_bytes(self, i: int) -> bytes:
        b = self._bytes.get(i)
        if b is None:
            if not 0 <= i < self.vocab_size:
                raise IndexError(f"token id {i} is outside the vocabulary ({self.vocab_size})")
            b = self._bytes[i] = bytes(CHAR_BYTES[c] for c in self.pieces[i])
        return b

    def decode(self, ids, errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)

    def special_id(self, text: str) -> int:
        return self.special[text]


class StreamDecoder:
    """Token ids -> text, one id at a time: a character split across tokens is held until it is complete."""

    def __init__(self, tok: Tokenizer):
        self._tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token: int) -> str:
        return self._dec.decode(self._tok.token_bytes(token))

    def pending(self) -> bool:
        return bool(self._dec.getstate()[0])
