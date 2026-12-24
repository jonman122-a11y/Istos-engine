"""Text to tokens and back, from what a GGUF file holds: byte-level merges, or sentence pieces with scores."""

from __future__ import annotations

import codecs
import heapq
import mmap
import struct
from functools import lru_cache
from pathlib import Path

import regex

from istos_serve.tokenizer import BYTE_CHARS, CHAR_BYTES

QUOTED = "\uf8f0"   # Put inside a control token's name, it makes the name plain text. Dropped before the text is split.
NORMAL, UNKNOWN, CONTROL, USER, BYTE = 1, 2, 3, 4, 6
_NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_ENDS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
# Qwen3.5 and 4. Qwen4's is written as in the assistant's tokenizer folder: (?i:'s) would also take the long s.
_MARKED = r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_QWEN4_ENDS = r"'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]"
_TAIL = r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
_THREES = _ENDS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}" + _TAIL
_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
_TEKKEN = (r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*"
           r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# How each named family splits text into words before merging, and whether a word that is a token is taken whole.
SPLITS = {
    **dict.fromkeys(("qwen2", "deepseek-r1-qwen", "stablelm2"), (_ENDS + r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}" + _TAIL, False)),
    "qwen35": (_ENDS + _MARKED, False),
    "qwen4": (_QWEN4_ENDS + _MARKED, False),
    **dict.fromkeys(("glm4", "chatglm-bpe"), (_THREES, False)),
    **dict.fromkeys(("llama3", "llama-v3", "llama-bpe", "falcon3", "pixtral", "lfm2"), (_THREES, True)),
    "tekken": (_TEKKEN, True),
    "command-r": (r"\p{N}|(?:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", False),
    **dict.fromkeys(("gpt-2", "gpt2", "mpt", "olmo"), (_GPT2, False)),
}


def metadata(path) -> dict:
    """The header values of a GGUF file."""
    with Path(path).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        at = 4

        def take(kind):
            nonlocal at
            value, = struct.unpack_from("<" + kind, data, at)
            at += struct.calcsize("<" + kind)
            return value

        def text():
            nonlocal at
            n = take("Q")
            value = data[at:at + n]
            at += n
            return value.decode("utf-8", "replace")

        def value(kind):
            nonlocal at
            if kind == 8:
                return text()
            if kind == 9:
                inner, n = take("I"), take("Q")
                if inner in _NUMBERS:
                    form = f"<{n}{_NUMBERS[inner]}"
                    values = list(struct.unpack_from(form, data, at))
                    at += struct.calcsize(form)
                    return values
                return [value(inner) for _ in range(n)]
            return take(_NUMBERS[kind])

        take("I")
        take("Q")
        found = {}
        for _ in range(take("Q")):
            key = text()
            found[key] = value(take("I"))
        return found


class Words:
    def __init__(self, meta: dict):
        get = lambda key, other=None: meta.get("tokenizer.ggml." + key, other)
        self.pieces: list[str] = get("tokens")
        kinds = get("token_type") or [NORMAL] * len(self.pieces)
        self.model, self.pre = get("model"), get("pre", "default")
        if self.pre == "qwen35" and meta.get("general.architecture") == "qwen4exp":   # The stock Qwen4 file names the older one.
            self.pre = "qwen4"
        self.bos, self.eos = get("bos_token_id"), get("eos_token_id")
        self.kinds = kinds
        self.ids = {}
        for i, piece in enumerate(self.pieces):
            self.ids.setdefault(piece, i)
        self.special = {self.pieces[i]: i for i, kind in enumerate(kinds) if kind in (CONTROL, USER)}
        self.controls = [self.pieces[i] for i, kind in enumerate(kinds) if kind == CONTROL]
        ordered = sorted(self.special, key=len, reverse=True)
        self._cut = regex.compile("(" + "|".join(map(regex.escape, ordered)) + ")") if ordered else None
        always = sorted((piece for piece, i in self.special.items() if kinds[i] == USER), key=len, reverse=True)
        self._cut_plain = regex.compile("(" + "|".join(map(regex.escape, always)) + ")") if always else None
        if self.model == "gpt2":
            if self.pre not in SPLITS:
                raise ValueError(f"the word splitting {self.pre!r} is not supported yet")
            pattern, self.whole = SPLITS[self.pre]
            self._split = regex.compile(pattern)
            self._rank = {}
            for i, pair in enumerate(get("merges") or ()):
                left, _, right = pair.partition(" ")
                self._rank.setdefault((left, right), i)
            self.add_bos = bool(get("add_bos_token", self.pre in ("tekken", "llama-bpe", "llama3", "llama-v3", "command-r")))
            if self.pre == "pixtral":
                self.add_bos = bool(get("add_bos_token", False))
        elif self.model == "llama":
            self._scores = get("scores")
            self.space_first = bool(get("add_space_prefix", True))
            self.add_bos = bool(get("add_bos_token", True))
            self._split = regex.compile(r"▁*[^▁]+|▁+")
        else:
            raise ValueError(f"the tokenizer {self.model!r} is not supported yet")
        self._word = lru_cache(1 << 17)(self._merge_bytes if self.model == "gpt2" else self._merge_pieces)

    # ---------------------------------------------------------------- merging
    def _merge_bytes(self, word: str) -> tuple[int, ...]:
        text = "".join(BYTE_CHARS[b] for b in word.encode("utf-8"))
        if self.whole and text in self.ids:
            return (self.ids[text],)
        parts = self._merge(list(text), lambda a, b: self._rank.get((a, b)))
        return tuple(i for part in parts for i in ([self.ids[part]] if part in self.ids else [self.ids[c] for c in part if c in self.ids]))

    def _merge_pieces(self, word: str) -> tuple[int, ...]:
        def rank(a, b):
            i = self.ids.get(a + b)
            return None if i is None or self.kinds[i] not in (NORMAL, USER) else -self._scores[i]

        out = []
        for part in self._merge(list(word), rank):
            if part in self.ids:
                out.append(self.ids[part])
            else:
                out += [self.ids.get(f"<0x{b:02X}>", 0) for b in part.encode("utf-8")]
        return tuple(out)

    @staticmethod
    def _merge(parts: list[str], rank) -> list[str]:
        """Join the best-ranked neighbours, leftmost first among equals, until none is left."""
        after, before, live = list(range(1, len(parts) + 1)), list(range(-1, len(parts) - 1)), [True] * len(parts)
        heap = []

        def offer(i):
            j = after[i]
            if j < len(parts) and (r := rank(parts[i], parts[j])) is not None:
                heapq.heappush(heap, (r, i, parts[i], parts[j]))

        for i in range(len(parts) - 1):
            offer(i)
        while heap:
            _, i, left, right = heapq.heappop(heap)
            j = after[i]
            if not live[i] or parts[i] != left or j >= len(parts) or parts[j] != right:
                continue
            parts[i], live[j] = left + right, False
            after[i] = after[j]
            if after[j] < len(parts):
                before[after[j]] = i
            offer(i)
            if before[i] >= 0:
                offer(before[i])
        return [part for part, kept in zip(parts, live) if kept]

    # ---------------------------------------------------------------- both ways
    def _split_words(self, part: str) -> list[int]:
        if not part:
            return []
        if self.model == "llama":   # Text after a control token starts anew, as at the beginning.
            part = ("▁" if self.space_first else "") + part.replace(" ", "▁")
        return [i for word in self._split.finditer(part) for i in self._word(word[0])]

    def encode(self, text: str, special: bool = True, start: bool = False, plain=None) -> list[int]:
        """special: control tokens written out in the text count as tokens. start: put the opening token first if the model wants it.
        plain: (from, to) places in the text that are words whatever they spell. With it, nothing is dropped from the text."""
        out = [self.bos] if start and self.add_bos and self.bos is not None else []
        cut = self._cut if special else self._cut_plain
        if plain is not None:
            done = 0
            for found in cut.finditer(text) if cut else ():
                if not any(a <= found.start() < b for a, b in plain):
                    out += self._split_words(text[done:found.start()])
                    out.append(self.special[found[0]])
                    done = found.end()
            return out + self._split_words(text[done:])
        for part in cut.split(text) if cut else [text]:
            if not part:
                continue
            if part in self.special and (special or self.kinds[self.special[part]] == USER):
                out.append(self.special[part])
                continue
            out += self._split_words(part.replace(QUOTED, ""))
        return out

    def raw(self, i: int) -> bytes:
        piece, kind = self.pieces[i], self.kinds[i]
        if kind in (CONTROL, USER, UNKNOWN):
            return piece.encode("utf-8")
        if self.model == "gpt2":
            return bytes(CHAR_BYTES[c] for c in piece if c in CHAR_BYTES)
        if kind == BYTE:
            return bytes([int(piece[3:5], 16)])
        return piece.replace("▁", " ").encode("utf-8")

    def reader(self):
        """push(id) -> the text it completes. A letter split over tokens is held until it is whole."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return lambda i: decoder.decode(self.raw(i))
