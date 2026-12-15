"""Build the Qwen4 MTP draft layer's runtime files.

Istos's MTP draft layer (src/model/mtp_draft.cpp) reads a runtime directory: dense.txt / dense.bin, experts.bin and
draft_vocab.bin. Use the Qwen4-35B-A3B Qwen4Exp nextn layer in a GGUF or the official BF16 MTP tensor files.

    python qwen4_mtp_rt.py --gguf <GGUF with blk.40> --draft-vocab <file> --out <new-dir>
    python qwen4_mtp_rt.py --hf <fetch-dir> --draft-vocab <file> --out <new-dir>

GGUF blk.40 names map to the draft layer's HF-style names as follows (math from vLLM qwen4_exp/nvidia/mtp.py).
  nextn.enorm / nextn.hnorm             pre_fc_norm_embedding / pre_fc_norm_hidden          (f32)
  nextn.eh_proj [H, 2H]                 fc_embedding = columns of one half, fc_hidden = the other   (q8_0)
                                        (--eh-order eh: embedding half first, the DeepSeek converter's order)
  nextn.hc_head_{norm,down,up}          hyper_connection_mixer.{hc_norm, input_mix_weight_down, _up}
  hc_{attn,ffn}_down_inject [LR+HC, D]  {attn,mlp}_hyper_connection.input_mix_weight_down (rows 0..LR-1) and
                                        .block_inject_weight (rows LR..)
  hc_{attn,ffn}_{norm,up}               {attn,mlp}_hyper_connection.{hc_norm, input_mix_weight_up}
  attn_{q,k,v,output}, attn_{q,k}_norm  self_attn.{q,k,v,o}_proj (q8_0), self_attn.{q,k}_norm (f32)
  ffn_gate_inp, ffn_gate_inp_shexp      mlp.gate (bf16), mlp.shared_expert_gate (bf16)
  ffn_{gate,up,down}_shexp              mlp.shared_expert.{gate,up,down}_proj (q8_0)
  ffn_{gate,up,down}_exps               experts.bin: Q2_0 blobs, re-quantized from the GGUF's dequantized values
The GGUF's norm weights already carry the Gemma "+1" (llama.cpp's converters add it); the tool prints their mean so
that can be checked. Everything is re-quantized from the dequantized GGUF values: no new model weights are fetched.
"""
from __future__ import annotations

import argparse
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from qwen4_mtp_fetch import TENSOR_COUNT, child, file_matches, load_manifest

VOCAB_SIZE = 248_320


def load_gguf():
    try:
        import gguf
    except ImportError as exc:
        raise ValueError("install a gguf package with Qwen4Exp support to use --gguf") from exc
    return gguf


def read_draft_vocab(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"draft vocabulary is not a file at {path}")
    with path.open("rb") as source:
        data = source.read(4 * VOCAB_SIZE + 1)
    if not 4 <= len(data) <= 4 * VOCAB_SIZE or len(data) % 4:
        raise ValueError("draft vocabulary must contain little-endian int32 token IDs")
    ids = set()
    for (token,) in struct.iter_unpack("<i", data):
        if not 0 <= token < VOCAB_SIZE or token in ids:
            raise ValueError(f"invalid or duplicate draft vocabulary ID {token}")
        ids.add(token)
    return data


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over the rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    if x.shape[-1] % 32:
        raise ValueError("Q8_0 requires a multiple of 32 values per row")
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q2_0(w: np.ndarray) -> np.ndarray:
    """[..., n] float32 -> Q2_0 blocks [..., n/64, 18]: fp16 d, then 16 bytes of 2-bit codes (code = q + 1, q in
    {-1, 0, 1, 2}, four per byte, lowest bits first). The scale minimises squared error over 17 candidates."""
    shape = w.shape
    x = w.reshape(-1, 64).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_d = np.zeros_like(amax)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        d = amax * f
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        q = np.clip(np.rint(x * inv), -1, 2)
        err = ((q * d - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_d = np.where(better, d, best_d)
    d16 = best_d.astype(np.float16)
    d = d16.astype(np.float32)
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    codes = (np.clip(np.rint(x * inv), -1, 2) + 1).astype(np.uint8)
    c = codes.reshape(-1, 16, 4)
    packed = (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(*shape[:-1], shape[-1] // 64, 18)


def bf16(x: np.ndarray) -> bytes:
    """float32 -> bf16 with round-to-nearest-even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray, H: int, FF: int) -> bytes:
    """gu: (2FF, H/64, 18) Q2_0 rows (gate 0..FF-1, up FF..2FF-1); dn: (H, FF/64, 18). The engine's blob
    (vendor/strata/include/strata/kernels/cpu/expert.hpp): gate/up rows interleaved, codes plane, then scales."""
    inter = np.empty_like(gu)
    inter[0::2] = gu[:FF]
    inter[1::2] = gu[FF:]
    return b"".join([inter[:, :, 2:].tobytes(), dn[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dn[:, :, :2].tobytes()])


# The official checkpoint's names, after "mtp." and "layers.0.", are the runtime's names. Kinds as from_gguf's.
HF_DENSE = (
    ("fc_embedding.weight", "q8_0"), ("fc_hidden.weight", "q8_0"),
    ("hyper_connection_mixer.hc_norm.weight", "norm"),
    ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16"),
    ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16"),
    ("attn_hyper_connection.block_inject_weight.weight", "bf16"), ("attn_hyper_connection.hc_norm.weight", "norm"),
    ("attn_hyper_connection.input_mix_weight_down.weight", "bf16"),
    ("attn_hyper_connection.input_mix_weight_up.weight", "bf16"),
    ("mlp_hyper_connection.block_inject_weight.weight", "bf16"), ("mlp_hyper_connection.hc_norm.weight", "norm"),
    ("mlp_hyper_connection.input_mix_weight_down.weight", "bf16"),
    ("mlp_hyper_connection.input_mix_weight_up.weight", "bf16"),
    ("mlp.gate.weight", "bf16"),
    ("mlp.shared_expert.down_proj.weight", "q8_0"), ("mlp.shared_expert.gate_proj.weight", "q8_0"),
    ("mlp.shared_expert.up_proj.weight", "q8_0"), ("mlp.shared_expert_gate.weight", "bf16"),
    ("self_attn.k_norm.weight", "norm"), ("self_attn.k_proj.weight", "q8_0"), ("self_attn.o_proj.weight", "q8_0"),
    ("self_attn.q_norm.weight", "norm"), ("self_attn.q_proj.weight", "q8_0"), ("self_attn.v_proj.weight", "q8_0"),
    ("pre_fc_norm_embedding.weight", "norm"), ("pre_fc_norm_hidden.weight", "norm"),
)


def expand_bf16(rows: np.ndarray) -> np.ndarray:
    return (rows.astype(np.uint32) << 16).view(np.float32)


def from_hf(a) -> None:
    """The runtime directory from qwen4_mtp_fetch.py's raw BF16 files. Norms are stored zero-centred in the
    checkpoint (the model applies 1 + w); the runtime, like the GGUF, wants the +1 applied, so every norm gets it
    (measured against the GGUF-built layer: GGUF mean = checkpoint mean + 1.00 for all seven, including hc_norm at
    3.18 and q_norm at 0.75, so a mean threshold would be wrong). gate_up_proj [NE, 2FF, H] holds gate rows first, then up (HF's fused
    layout). The indexer tensors (self_attn.indexer.*) serve long-context sparse attention; the draft layer does not
    read them, as the GGUF never carried them."""
    root = a.hf.resolve()
    manifest = load_manifest(root)
    if len(manifest) != TENSOR_COUNT or len({entry["revision"] for entry in manifest.values()}) != 1:
        raise ValueError("expected a complete manifest from one MTP checkpoint revision")

    def hf(rt: str) -> np.ndarray:
        names = [name for name in ("mtp." + rt, "mtp.layers.0." + rt) if name in manifest]
        if len(names) != 1:
            raise ValueError(f"expected exactly one manifest entry for {rt}")
        name = names[0]
        entry = manifest[name]
        if not rt.startswith("mlp.experts.") and (
            len(entry["shape"]) not in (1, 2) or entry["range"][1] - entry["range"][0] + 1 > (128 << 20)
        ):
            raise ValueError(f"invalid dense tensor shape or size for {name}")
        path = child(root, name + ".bin")
        if not file_matches(path, entry):
            raise ValueError(f"size or SHA-256 mismatch for {name}")
        return np.memmap(path, dtype="<u2", mode="r", shape=tuple(entry["shape"]))

    a.out.mkdir(parents=True, exist_ok=True)
    lines, off = [], 0
    with open(a.out / "dense.bin", "wb") as fd:
        for name, kind in HF_DENSE:
            arr = expand_bf16(hf(name))
            if kind == "norm":
                mean = float(arr.mean())
                arr = arr + 1.0
                print(f"  norm {name}: checkpoint mean {mean:.4f} -> {float(arr.mean()):.4f}")
                kind = "f32"
            rows, cols = (1, arr.size) if arr.ndim == 1 else arr.shape
            raw = q8_0(arr) if kind == "q8_0" else bf16(arr) if kind == "bf16" else arr.astype(np.float32).tobytes()
            pad = (-off) % 256
            fd.write(b"\0" * pad)
            off += pad
            fd.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (a.out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    gu_all, down = hf("mlp.experts.gate_up_proj"), hf("mlp.experts.down_proj")
    if gu_all.ndim != 3:
        raise ValueError("expected a three-dimensional gate/up tensor")
    NE, FF2, H = gu_all.shape
    FF = FF2 // 2
    if FF2 % 2 or FF % 64 or H % 64 or down.shape != (NE, H, FF):
        raise ValueError(f"incompatible gate/up and down shapes {gu_all.shape} and {down.shape}")
    with open(a.out / "experts.bin", "wb") as f:
        for e in range(NE):
            gate_up = q2_0(expand_bf16(gu_all[e]))
            down_proj = q2_0(expand_bf16(down[e]))
            f.write(blob_of(gate_up, down_proj, H, FF))
    print(f"dense.bin {off} B, {len(lines)} tensors, NE {NE} FF {FF} H {H}")


def from_gguf(a) -> None:
    gguf = load_gguf()
    r = gguf.GGUFReader(str(a.gguf))
    pre = f"blk.{a.layer}."
    tens = {t.name[len(pre):]: t for t in r.tensors if t.name.startswith(pre)}
    if "nextn.eh_proj.weight" not in tens:
        raise ValueError(f"{a.gguf}: no {pre}nextn.eh_proj.weight")

    def deq(name: str) -> np.ndarray:
        t = tens[name]
        x = gguf.quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)
        return x.reshape([int(d) for d in reversed(t.shape)]) if x.ndim == 1 and len(t.shape) > 1 else x

    H = int(tens["nextn.enorm.weight"].shape[0])
    D = int(tens["nextn.hnorm.weight"].shape[0])
    HC = D // H
    a.out.mkdir(parents=True, exist_ok=True)
    lines, off = [], 0
    with (a.out / "dense.bin").open("wb") as fd:
        def put(name: str, kind: str, arr: np.ndarray) -> None:
            nonlocal off
            arr = np.asarray(arr, dtype=np.float32)
            rows, cols = (1, arr.size) if arr.ndim == 1 else arr.shape
            raw = q8_0(arr) if kind == "q8_0" else bf16(arr) if kind == "bf16" else arr.astype(np.float32).tobytes()
            pad = (-off) % 256
            fd.write(b"\0" * pad)
            off += pad
            fd.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

        for gname in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight", "hc_attn_norm.weight",
                      "attn_q_norm.weight"):
            print(f"  norm {gname}: mean {deq(gname).mean():.4f} (about 1 when the +1 is applied)")
        eh = deq("nextn.eh_proj.weight")                      # (H, 2H)
        e_half, h_half = (eh[:, :H], eh[:, H:]) if a.eh_order == "eh" else (eh[:, H:], eh[:, :H])
        put("fc_embedding.weight", "q8_0", e_half)
        put("fc_hidden.weight", "q8_0", h_half)
        put("hyper_connection_mixer.hc_norm.weight", "f32", deq("nextn.hc_head_norm.weight"))
        put("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", deq("nextn.hc_head_down.weight"))
        put("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", deq("nextn.hc_head_up.weight"))
        LR = int(tens["nextn.hc_head_down.weight"].shape[1])
        for g, h in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            di = deq(f"hc_{g}_down_inject.weight")  # (LR + HC, D), down rows first
            if di.shape != (LR + HC, D):
                raise ValueError(f"unexpected {g} down/inject shape {di.shape}")
            put(f"{h}.block_inject_weight.weight", "bf16", di[LR:])
            put(f"{h}.hc_norm.weight", "f32", deq(f"hc_{g}_norm.weight"))
            put(f"{h}.input_mix_weight_down.weight", "bf16", di[:LR])
            put(f"{h}.input_mix_weight_up.weight", "bf16", deq(f"hc_{g}_up.weight"))
        put("mlp.gate.weight", "bf16", deq("ffn_gate_inp.weight"))
        put("mlp.shared_expert.down_proj.weight", "q8_0", deq("ffn_down_shexp.weight"))
        put("mlp.shared_expert.gate_proj.weight", "q8_0", deq("ffn_gate_shexp.weight"))
        put("mlp.shared_expert.up_proj.weight", "q8_0", deq("ffn_up_shexp.weight"))
        put("mlp.shared_expert_gate.weight", "bf16", deq("ffn_gate_inp_shexp.weight").reshape(1, -1))
        put("self_attn.k_norm.weight", "f32", deq("attn_k_norm.weight"))
        put("self_attn.k_proj.weight", "q8_0", deq("attn_k.weight"))
        put("self_attn.o_proj.weight", "q8_0", deq("attn_output.weight"))
        put("self_attn.q_norm.weight", "f32", deq("attn_q_norm.weight"))
        put("self_attn.q_proj.weight", "q8_0", deq("attn_q.weight"))
        put("self_attn.v_proj.weight", "q8_0", deq("attn_v.weight"))
        put("pre_fc_norm_embedding.weight", "f32", deq("nextn.enorm.weight"))
        put("pre_fc_norm_hidden.weight", "f32", deq("nextn.hnorm.weight"))
    (a.out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    gate, up, down = deq("ffn_gate_exps.weight"), deq("ffn_up_exps.weight"), deq("ffn_down_exps.weight")
    NE, FF = gate.shape[0], gate.shape[1]
    if gate.shape != (NE, FF, H) or up.shape != (NE, FF, H) or down.shape != (NE, H, FF):
        raise ValueError(f"incompatible expert shapes {gate.shape}, {up.shape} and {down.shape}")
    err = 0.0
    with open(a.out / "experts.bin", "wb") as f:
        for e in range(NE):
            gu = q2_0(np.concatenate([gate[e], up[e]], axis=0))
            dn = q2_0(down[e])
            f.write(blob_of(gu, dn, H, FF))
            if e < 4:   # reconstruction error, a sanity check only
                c = ((gu[..., 2:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(2 * FF, -1, 64).astype(np.float32) - 1
                dd = gu[..., :2].copy().view(np.float16).astype(np.float32)
                rec = (c * dd).reshape(2 * FF, H)
                ref = np.concatenate([gate[e], up[e]], axis=0)
                err += float(((rec - ref) ** 2).sum() / (ref ** 2).sum())
    print(f"  experts: {NE} x {2 * FF}x{H} + {H}x{FF}, Q2_0; relative squared error (first 4, gate/up) {err / 4:.4f}")
    print(f"dense.bin {off} B, {len(lines)} tensors, H {H} HC {HC} LR {LR} NE {NE} FF {FF}, eh-order {a.eh_order}")
    for line in lines:
        print("  " + line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path)
    source.add_argument("--hf", type=Path, help="directory containing the fetched BF16 MTP tensors")
    parser.add_argument("--out", required=True, type=Path, help="new runtime directory")
    parser.add_argument("--layer", type=int, default=40)
    parser.add_argument("--eh-order", choices=("eh", "he"), default="eh")
    parser.add_argument("--draft-vocab", required=True, type=Path, help="binary token shortlist for this tokenizer")
    args = parser.parse_args()
    try:
        if args.out.exists() or args.out.is_symlink():
            raise ValueError(f"output directory already exists at {args.out}")
        output = args.out.resolve()
        vocab = read_draft_vocab(args.draft_vocab)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mtp-build-") as staging:
            args.out = Path(staging) / "runtime"
            build = from_hf if args.hf is not None else from_gguf
            build(args)
            (args.out / "draft_vocab.bin").write_bytes(vocab)
            args.out.rename(output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"runtime files written to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
