"""Writes the drafter's file for istos-any (--draft) from Qwen's official tensors, in the format asked for each kind of matrix.

python draft_file.py SOURCE OUT.gguf [--experts iq4_nl] [--attention q8_0] [--embed q8_0] [--shared q8_0] [--hyper bf16]
                                     [--router bf16] [--list WORDS]

SOURCE is the folder of the official tensors (manifest.json, BF16) or a draft.gguf in F32 or BF16 (tiny_draft.py's).
Formats: bf16, q8_0 (8 bits), iq4_nl (4 bits). Norms are F32 with the model's + 1 applied. WORDS is the short list: a file of
32-bit token ids. The layout is in src/any/DRAFT.md. One tensor, or a few experts, are in memory at a time.
It needs only numpy for the official tensors: Istos Desktop ships this file (tools/desktop/drafter.py runs it).
"""
import argparse
import json
import os
import struct
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

I32, STR, LIST = 5, 8, 9      # GGUF's numbers for the kinds of a key
NUMBERS = {I32: "i"}          # the numbers written here
DRAFT = "qwen4exp-mtp"
TYPES = {"f32": 0, "bf16": 30, "q8_0": 8, "iq4_nl": 20}
BYTES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 20: (32, 18)}      # values and bytes of a block
NONLINEAR = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
# the nearest of the sixteen for every half step from -128 to 128: all the borders between them lie on half steps
NEAREST = np.abs(np.arange(-128, 128, 0.5, np.float32)[:, None] + 0.25 - NONLINEAR).argmin(1).astype(np.uint8)

KINDS = {"attention": ("blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_v", "blk.0.attn_output"),
         "embed": ("nextn.e_proj", "nextn.h_proj"),
         "experts": ("blk.0.ffn_gate_exps", "blk.0.ffn_up_exps", "blk.0.ffn_down_exps"),
         "shared": ("blk.0.ffn_gate_shexp", "blk.0.ffn_up_shexp", "blk.0.ffn_down_shexp"),
         "router": ("blk.0.ffn_gate_inp", "blk.0.ffn_gate_inp_shexp"),
         "hyper": tuple(f"blk.0.hc_{p}_{w}" for p in ("attn", "ffn") for w in ("down", "up", "inject"))
         + ("nextn.hc_head_down", "nextn.hc_head_up")}
# our name -> (Qwen's name, whether the model's + 1 is applied)
OFFICIAL = {
    "nextn.enorm": ("pre_fc_norm_embedding", True), "nextn.hnorm": ("pre_fc_norm_hidden", True),
    "nextn.e_proj": ("fc_embedding", False), "nextn.h_proj": ("fc_hidden", False),
    "nextn.hc_head_norm": ("hyper_connection_mixer.hc_norm", True),
    "nextn.hc_head_down": ("hyper_connection_mixer.input_mix_weight_down", False),
    "nextn.hc_head_up": ("hyper_connection_mixer.input_mix_weight_up", False),
    "blk.0.attn_q": ("self_attn.q_proj", False), "blk.0.attn_k": ("self_attn.k_proj", False),
    "blk.0.attn_v": ("self_attn.v_proj", False), "blk.0.attn_output": ("self_attn.o_proj", False),
    "blk.0.attn_q_norm": ("self_attn.q_norm", True), "blk.0.attn_k_norm": ("self_attn.k_norm", True),
    "blk.0.ffn_gate_inp": ("mlp.gate", False), "blk.0.ffn_gate_inp_shexp": ("mlp.shared_expert_gate", False),
    "blk.0.ffn_gate_shexp": ("mlp.shared_expert.gate_proj", False), "blk.0.ffn_up_shexp": ("mlp.shared_expert.up_proj", False),
    "blk.0.ffn_down_shexp": ("mlp.shared_expert.down_proj", False),
}
for _ours, _theirs in (("attn", "attn"), ("ffn", "mlp")):
    for _part, _name, _plus in (("norm", "hc_norm", True), ("down", "input_mix_weight_down", False),
                                ("up", "input_mix_weight_up", False), ("inject", "block_inject_weight", False)):
        OFFICIAL[f"blk.0.hc_{_ours}_{_part}"] = (f"{_theirs}_hyper_connection.{_name}", _plus)
DEFAULT = {"attention": "q8_0", "embed": "q8_0", "experts": "iq4_nl", "shared": "q8_0", "router": "bf16", "hyper": "bf16"}


# ------------------------------------------------------------------------------------------------ the formats
def q8_0(x):
    """x [blocks, 32] -> bytes: a 16-bit scale and 32 signed bytes. The largest of a block takes +-127."""
    d = (np.abs(x).max(1) / 127).astype(np.float16)
    codes = np.clip(np.rint(x / np.where(d == 0, 1, d.astype(np.float32))[:, None]), -127, 127).astype(np.int8)
    out = np.empty((len(x), 34), np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = codes.view(np.uint8)
    return out


def iq4_nl(x):
    """x [blocks, 32] -> bytes: a 16-bit scale and 32 codes of 4 bits, value = scale * NONLINEAR[code].
    Several first scales are tried; for each the codes' best scale (least squares) and the codes again for it."""
    def codes_for(d):
        steps = x / np.where(d == 0, 1, d)[:, None]
        return NEAREST[np.clip(np.floor(steps * 2) + 256, 0, 511).astype(np.int16)]

    largest = x[np.arange(len(x)), np.abs(x).argmax(1)]
    best_error, best_d, best_codes = np.full(len(x), np.inf, np.float32), np.zeros(len(x), np.float16), None
    for end in (-127, 113, -104, 89):
        values = NONLINEAR[codes_for(largest / end)]
        d = ((x * values).sum(1) / (values * values).sum(1)).astype(np.float16)
        codes = codes_for(d.astype(np.float32))
        error = ((x - NONLINEAR[codes] * d.astype(np.float32)[:, None]) ** 2).sum(1)
        better = error < best_error
        if best_codes is None:
            best_codes = codes.copy()
        best_error, best_d, best_codes[better] = np.where(better, error, best_error), np.where(better, d, best_d), codes[better]
    out = np.empty((len(x), 18), np.uint8)
    out[:, :2] = best_d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = best_codes[:, :16] | best_codes[:, 16:] << 4
    return out


def brain(x):
    """Rounded to the nearest BF16, ties to even."""
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def packed(x, kind):
    x = np.ascontiguousarray(x, np.float32)
    if kind == 0:
        return x.tobytes()
    if kind == 30:
        return brain(x).tobytes()
    if x.shape[-1] % 32:
        raise SystemExit("a quantised matrix needs rows of a multiple of 32")
    return (q8_0 if kind == 8 else iq4_nl)(x.reshape(-1, 32)).tobytes()


def decode(data, shape, kind, index=slice(None)):
    """A quantised tensor (8 or 20) from its own bytes, or what an int on the first axis names, in float64."""
    block, size = BYTES[kind]
    of = int(np.prod(shape if isinstance(index, slice) else shape[1:], dtype=np.int64)) // block * size
    start = 0 if isinstance(index, slice) else int(index) * of
    raw = np.array(data[start:start + of]).reshape(-1, size)
    d = raw[:, :2].copy().view("<f2").astype(np.float64)
    if kind == 8:
        values = raw[:, 2:].view(np.int8).astype(np.float64)
    else:
        codes = raw[:, 2:]
        values = NONLINEAR.astype(np.float64)[np.concatenate([codes & 15, codes >> 4], 1)]
    return (d * values).reshape(shape if isinstance(index, slice) else shape[1:])


# ------------------------------------------------------------------------------------------------ the two sources
def source_of(path):
    """Every tensor of the drafter: name -> (numpy shape, a function of an index on the first axis, float32)."""
    path = Path(path)
    if path.is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tiny_qwen4 import header
        data = np.memmap(path, np.uint8, "r")
        found = {}
        for name, (shape, kind, at) in header(path)[1].items():
            if kind not in (0, 30):
                raise SystemExit(f"{name} is already quantised")
            part = data[at:at + int(np.prod(shape, dtype=np.int64)) * BYTES[kind][1]].view("<f4" if kind == 0 else "<u2").reshape(shape)
            found[name] = shape, lambda i, p=part, k=kind: numbers(p[i], k)
        return found
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))

    def mapped(name):
        full = next(f for f in ("mtp." + name, "mtp.layers.0." + name) if f in manifest)
        if manifest[full]["dtype"] != "BF16":
            raise SystemExit(f"{full} is {manifest[full]['dtype']}, expected BF16")
        return np.memmap(path / (full + ".bin"), "<u2", "r", shape=tuple(manifest[full]["shape"]))

    found = {}
    for ours, (name, plus) in OFFICIAL.items():
        a = mapped(name + ".weight")
        found[ours + ".weight"] = a.shape, lambda i, a=a, p=plus: numbers(a[i], 30) + np.float32(p)
    fused, down = mapped("mlp.experts.gate_up_proj"), mapped("mlp.experts.down_proj")
    wide = fused.shape[1] // 2     # the gate's rows first, then the up projection's
    half = (len(fused), wide, fused.shape[2])
    found["blk.0.ffn_gate_exps.weight"] = half, lambda i: numbers(fused[i, :wide], 30)
    found["blk.0.ffn_up_exps.weight"] = half, lambda i: numbers(fused[i, wide:], 30)
    found["blk.0.ffn_down_exps.weight"] = down.shape, lambda i: numbers(down[i], 30)
    return found


def numbers(part, kind):
    if kind == 30:
        return (np.array(part, np.uint32) << 16).view(np.float32)
    return np.array(part, np.float32)


# ------------------------------------------------------------------------------------------------ the file
def write(path, meta, tensors):
    """tensors: name -> (numpy shape, ggml type, function yielding the tensor's bytes in pieces)."""
    def text(s):
        s = s.encode()
        return struct.pack("<Q", len(s)) + s

    def value(kind, v):
        if kind == STR:
            return text(v)
        if kind == LIST:
            inner, items = v
            return struct.pack("<IQ", inner, len(items)) + b"".join(value(inner, i) for i in items)
        return struct.pack("<" + NUMBERS[kind], v)

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, (kind, v) in meta.items():
        head += text(key) + struct.pack("<I", kind) + value(kind, v)
    at, sizes = 0, {}
    for name, (shape, kind, _) in tensors.items():
        block, size = BYTES[kind]
        sizes[name] = int(np.prod(shape, dtype=np.int64)) // block * size
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape[::-1]) + struct.pack("<IQ", kind, at)
        at += sizes[name] + -sizes[name] % 32
    with open(path, "wb") as out:
        out.write(head + b"\0" * (-len(head) % 32))
        for name, (_, _, pieces) in tensors.items():
            written = sum(out.write(piece) for piece in pieces())
            if written != sizes[name]:
                raise SystemExit(f"{name}: {written} bytes written, {sizes[name]} announced")
            out.write(b"\0" * (-written % 32))


def several(make, count):
    """make(0), make(1), ... in order, a few worked out side by side."""
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for i in range(count):
            waiting.append(pool.submit(make, i))
            if len(waiting) > workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def convert(source, out, formats, words=None):
    found = source_of(source)
    kind_of = {name + ".weight": TYPES[formats[kind]] for kind, names in KINDS.items() for name in names}
    tensors = {}
    for name, (shape, get) in found.items():
        kind = 0 if name.endswith("norm.weight") else kind_of[name]

        def pieces(shape=shape, get=get, kind=kind):
            if len(shape) == 3:
                yield from several(lambda e: packed(get(e), kind), shape[0])
            else:
                yield packed(get(slice(None)), kind)
        tensors[name] = shape, kind, pieces
    meta = {"general.architecture": (STR, DRAFT), "general.name": (STR, "Qwen4 drafter " + " ".join(
        f"{k}={v}" for k, v in formats.items()))}
    if words is not None:
        meta[DRAFT + ".shortlist"] = (LIST, (I32, [int(w) for w in words]))
    write(out, meta, tensors)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    for kind, form in DEFAULT.items():
        p.add_argument("--" + kind, choices=("bf16", "q8_0", "iq4_nl"), default=form)
    p.add_argument("--list", type=Path)
    a = p.parse_args()
    words = np.fromfile(a.list, "<i4") if a.list else None
    convert(a.source, a.out, {kind: getattr(a, kind) for kind in DEFAULT}, words)
    print(f"{a.out}: {a.out.stat().st_size / 2 ** 20:.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
