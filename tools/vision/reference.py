"""Istos vision encoder, numpy float32 reference (Qwen3.8-Flash-Next mmproj, projector `qwen3vl_merger`).

Two modes:
  qwen  (default)  the original Qwen3-VL behaviour as transformers defines it (Qwen2VLImageProcessor + the
                   Qwen3VLVisionModel), in float32. This is the target: istos-vision must match it.
  mtmd             llama.cpp mtmd as strata-vision.exe runs it, kept to reproduce the oracle for diagnosis.
README.md lists every difference between the two with its source. All code here is our own.

    python reference.py --mmproj <mmproj.gguf> <image> <out.sve1> [--mode qwen|mtmd] [--min-tokens N]
                        [--max-tokens N] [--min-pixels N --max-pixels N] [--resize torch|pil]
                        [--vit-gelu tanh|erf] [--stages-dir DIR] [--rgb-npy FILE] [--threads N]

The reference defaults to a fixed budget of 1024 merged tokens. Use `--help` for image budget options.

Stages (each written by --stages-dir as <name>.npy, the same names istos-vision.exe writes with ISTOS_VISION_DUMP):
    rgb          uint8 [H0, W0, 3]   decoded picture (qwen: alpha composited on white; mtmd: alpha dropped)
    resized      uint8 [H, W, 3]     qwen: smart_resize grid, bicubic straight to it; mtmd: fit + black padding
    pixels       f32   [3, H, W]     normalised, planar
    patch_embed  f32   [N, C]        both temporal kernels on the same picture, summed, + bias; merge-window order
    pos_embed    f32   [N, C]        48x48 learned table, bilinear with aligned corners to the patch grid
    embed        f32   [N, C]        patch_embed + pos_embed
    block_00..   f32   [N, C]        output of each ViT block
    post_ln      f32   [N, C]
    merger_hidden f32  [N/4, 4C]     GELU(mm.0 (4 merged patches) + b)   (qwen: exact erf GELU; mtmd: tanh)
    output       f32   [N/4, P]      mm.2 + b: the vectors in the SVE1 record, row i at (x = i % nx, y = i / nx)
N = patches (H/16 * W/16), C = 1152, P = 2560.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _pre_threads() -> None:
    """--threads N caps the BLAS pool; it has to be set before numpy loads."""
    if "--threads" in sys.argv:
        i = sys.argv.index("--threads")
        if i + 1 < len(sys.argv):
            for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[var] = sys.argv[i + 1]


if __name__ == "__main__":
    _pre_threads()

import numpy as np  # noqa: E402

F32 = np.float32

# ----------------------------------------------------------------------------------------------------------- GGUF

GGUF_MAGIC = b"GGUF"
GGML_F32, GGML_F16, GGML_BF16 = 0, 1, 30
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9


@dataclass
class TensorInfo:
    name: str
    dims: list[int]          # ggml order: dims[0] is the fastest-moving (row length)
    ggml_type: int
    offset: int              # from the start of the data section

    @property
    def shape(self) -> tuple[int, ...]:   # numpy (C) order
        return tuple(reversed(self.dims))

    @property
    def count(self) -> int:
        return int(np.prod(self.dims, dtype=np.int64))


class GGUFFile:
    """A small GGUF v2/v3 reader: metadata, tensor table and lazily read tensors (F32, F16, BF16 -> float32)."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        self.meta: dict[str, object] = {}
        self.tensors: dict[str, TensorInfo] = {}
        with open(self.path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"{self.path}: not a GGUF file")
            version = self._u(f, "I")
            if version not in (2, 3):
                raise ValueError(f"{self.path}: GGUF version {version} is not supported")
            n_tensors, n_kv = self._u(f, "Q"), self._u(f, "Q")
            for _ in range(n_kv):
                key = self._str(f)
                self.meta[key] = self._value(f, self._u(f, "I"))
            for _ in range(n_tensors):
                name = self._str(f)
                nd = self._u(f, "I")
                dims = [self._u(f, "Q") for _ in range(nd)]
                self.tensors[name] = TensorInfo(name, dims, self._u(f, "I"), self._u(f, "Q"))
            align = int(self.meta.get("general.alignment", 32))
            self.data_start = (f.tell() + align - 1) // align * align
        self._mm = None

    @staticmethod
    def _u(f, fmt: str):
        size = struct.calcsize("<" + fmt)
        raw = f.read(size)
        if len(raw) != size:
            raise ValueError("GGUF file ends early")
        return struct.unpack("<" + fmt, raw)[0]

    def _str(self, f) -> str:
        n = self._u(f, "Q")
        return f.read(n).decode("utf-8")

    def _value(self, f, t: int):
        if t == _STRING:
            return self._str(f)
        if t == _ARRAY:
            et, n = self._u(f, "I"), self._u(f, "Q")
            return [self._value(f, et) for _ in range(n)]
        if t not in _SCALAR:
            raise ValueError(f"GGUF value type {t} is not supported")
        return self._u(f, _SCALAR[t])

    def tensor(self, name: str) -> np.ndarray:
        """The tensor as float32 in numpy order (a fresh array)."""
        info = self.tensors[name]
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        start = self.data_start + info.offset
        if info.ggml_type == GGML_F32:
            raw = np.frombuffer(self._mm, dtype="<f4", count=info.count, offset=start)
            return raw.astype(F32).reshape(info.shape)
        if info.ggml_type == GGML_F16:
            raw = np.frombuffer(self._mm, dtype="<f2", count=info.count, offset=start)
            return raw.astype(F32).reshape(info.shape)
        if info.ggml_type == GGML_BF16:
            raw = np.frombuffer(self._mm, dtype="<u2", count=info.count, offset=start)
            return bf16_to_f32(raw).reshape(info.shape)
        raise ValueError(f"{name}: ggml type {info.ggml_type} is not supported by the reference")


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """BF16 bit patterns (uint16) to float32: the 16 bits are the top half of the float."""
    return (raw_u16.astype(np.uint32) << 16).view(F32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 to BF16 bit patterns, round to nearest even (NaN kept quiet). Used by tests and the GGUF writer."""
    u = np.ascontiguousarray(x, dtype=F32).view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    out = ((u + rounding) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    if np.any(nan):
        out[nan] = ((u[nan] >> 16) | 0x40).astype(np.uint16)
    return out


def write_gguf(path: str | os.PathLike, meta: dict[str, object], tensors: dict[str, tuple[np.ndarray, int]],
               alignment: int = 32) -> None:
    """A minimal GGUF v3 writer (tests build tiny synthetic models with it). tensors: name -> (array in numpy
    order, ggml type F32/F16/BF16)."""
    def s(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv(key: str, v) -> bytes:
        if isinstance(v, bool):
            return s(key) + struct.pack("<IB", 7, int(v))
        if isinstance(v, int):
            return s(key) + struct.pack("<II", 4, v)
        if isinstance(v, float):
            return s(key) + struct.pack("<If", 6, v)
        if isinstance(v, str):
            return s(key) + struct.pack("<I", _STRING) + s(v)
        if isinstance(v, list):
            if all(isinstance(e, bool) for e in v):
                return s(key) + struct.pack("<IIQ", _ARRAY, 7, len(v)) + b"".join(struct.pack("<B", int(e)) for e in v)
            if all(isinstance(e, float) for e in v):
                return s(key) + struct.pack("<IIQ", _ARRAY, 6, len(v)) + b"".join(struct.pack("<f", e) for e in v)
            if all(isinstance(e, int) for e in v):
                return s(key) + struct.pack("<IIQ", _ARRAY, 4, len(v)) + b"".join(struct.pack("<I", e) for e in v)
        raise TypeError(f"{key}: unsupported metadata value {v!r}")

    blobs, infos, offset = [], [], 0
    for name, (arr, gtype) in tensors.items():
        if gtype == GGML_F32:
            data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif gtype == GGML_F16:
            data = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif gtype == GGML_BF16:
            data = f32_to_bf16_bits(np.asarray(arr, dtype=F32)).astype("<u2").tobytes()
        else:
            raise ValueError(gtype)
        dims = list(reversed(arr.shape))
        infos.append(s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<IQ", gtype, offset))
        pad = (-len(data)) % alignment
        blobs.append(data + b"\0" * pad)
        offset += len(data) + pad
    meta = dict(meta)
    meta.setdefault("general.alignment", alignment)
    head = GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), len(meta))
    head += b"".join(kv(k, v) for k, v in meta.items()) + b"".join(infos)
    head += b"\0" * ((-len(head)) % alignment)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)


# --------------------------------------------------------------------------------------------------------- config

@dataclass
class VisionConfig:
    image_size: int = 768
    patch: int = 16
    width: int = 1152
    ffn: int = 4304
    blocks: int = 27
    heads: int = 16
    eps: float = 1e-6
    merge: int = 2
    proj_dim: int = 2560
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    rope_theta: float = 10000.0
    pos_side: int = 48

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @staticmethod
    def from_gguf(g: GGUFFile) -> "VisionConfig":
        m = g.meta
        proj = m.get("clip.projector_type")
        if proj != "qwen3vl_merger":
            raise ValueError(f"projector {proj!r}: only qwen3vl_merger is implemented")
        if not m.get("clip.use_gelu", False):
            raise ValueError("clip.use_gelu is not set: this encoder implements the tanh GELU only")
        if any(m.get("clip.vision.is_deepstack_layers", []) or []):
            raise ValueError("deepstack layers are not implemented")
        pos = g.tensors["v.position_embd.weight"]
        side = int(round(math.sqrt(pos.dims[1])))
        if side * side != pos.dims[1]:
            raise ValueError("the position table is not square")
        return VisionConfig(
            image_size=int(m["clip.vision.image_size"]), patch=int(m["clip.vision.patch_size"]),
            width=int(m["clip.vision.embedding_length"]), ffn=int(m["clip.vision.feed_forward_length"]),
            blocks=int(m["clip.vision.block_count"]), heads=int(m["clip.vision.attention.head_count"]),
            eps=float(m["clip.vision.attention.layer_norm_epsilon"]),
            merge=int(m.get("clip.vision.spatial_merge_size", 2)), proj_dim=int(m["clip.vision.projection_dim"]),
            mean=tuple(float(v) for v in m["clip.vision.image_mean"]),
            std=tuple(float(v) for v in m["clip.vision.image_std"]), pos_side=side)


# --------------------------------------------------------------------------------------------- token budgets

DEFAULT_TOKENS = 1024
MTMD_DEFAULT_TOKENS = (8, 4096)          # mtmd's qwen-VL limits when no --min/--max-tokens is given
# transformers' Qwen2VLImageProcessor class defaults (size shortest_edge / longest_edge, in pixels). A checkpoint's
# preprocessor_config.json overrides them; the one for this model is not on this PC (see README).
QWEN_PROCESSOR_CLASS_PIXELS = (56 * 56, 28 * 28 * 1280)


def token_pixels(tokens: int, patch: int = 16, merge: int = 2) -> int:
    return tokens * (patch * merge) ** 2


# --------------------------------------------------------------------------------------------- grid selection

def smart_resize_qwen(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """The original grid rule (transformers qwen2_vl smart_resize), in double precision with Python's
    round-half-to-even. Returns (height, width), multiples of factor. Raises for an aspect ratio above 200."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor          # may be 0 for a side under factor/2: then the min branch
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _round_half_away(x: F32) -> int:
    """std::round on a non-negative float: exact in double, since a float plus 0.5 is representable there."""
    return int(math.floor(float(x) + 0.5))


def choose_size(width: int, height: int, min_tokens: int, max_tokens: int, patch: int = 16,
                merge: int = 2) -> tuple[int, int]:
    """mtmd's grid: (width, height). The same rule as smart_resize_qwen but in float32, rounding half away from
    zero, and with each rounded side kept at least one factor. Usually equal to the original; not at .5 ties
    (an 80 px side: original 64, mtmd 96) or for sides under 16 px."""
    if width <= 0 or height <= 0:
        return 0, 0
    align = patch * merge
    fa = F32(align)
    min_px = min_tokens * align * align
    max_px = max_tokens * align * align

    def by(x: F32, op) -> int:
        return int(op(F32(F32(x) / fa))) * align

    w_bar = max(align, _round_half_away(F32(F32(width) / fa)) * align)
    h_bar = max(align, _round_half_away(F32(F32(height) / fa)) * align)
    if max_px > 0 and h_bar * w_bar > max_px:
        beta = np.sqrt(F32(F32(F32(height) * F32(width)) / F32(max_px)), dtype=F32)
        h_bar = max(align, by(F32(F32(height) / beta), np.floor))
        w_bar = max(align, by(F32(F32(width) / beta), np.floor))
    elif min_px > 0 and h_bar * w_bar < min_px:
        beta = np.sqrt(F32(F32(min_px) / F32(F32(height) * F32(width))), dtype=F32)
        h_bar = by(F32(F32(height) * beta), np.ceil)
        w_bar = by(F32(F32(width) * beta), np.ceil)
    return w_bar, h_bar


# ------------------------------------------------------------------------------------------------------ resize

_PRECISION_BITS = 32 - 8 - 2


def _bicubic(x: float) -> float:
    """The a = -0.5 cubic kernel (Pillow's, and torch's for antialiased bicubic)."""
    a = -0.5
    if x < 0.0:
        x = -x
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def resample_coefficients(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pillow/mtmd fixed-point taps: per output pixel the first input index, the input count and the weights
    [out, ksize] (double, same operation order as the C code, then * 2^22 rounded half away from zero)."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    first = np.zeros(out_size, np.int64)
    count = np.zeros(out_size, np.int64)
    weights = np.zeros((out_size, ksize), np.int64)
    fxp = math.ldexp(1.0, _PRECISION_BITS)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = max(int(center - support + 0.5), 0)      # int(): truncation toward zero, as the C cast
        xmax = min(int(center + support + 0.5), in_size) - xmin
        w = [_bicubic(((x + xmin) - center + 0.5) * ss) for x in range(xmax)]
        ww = 0.0
        for v in w:
            ww += v
        if ww != 0.0:
            w = [v / ww for v in w]
        for x, v in enumerate(w):
            weights[xx, x] = int(v * fxp + (-0.5 if v < 0 else 0.5))
        first[xx], count[xx] = xmin, xmax
    return first, count, weights


def float_coefficients(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """torch's antialiased bicubic taps (what torchvision's tensor resize uses): the same support and a = -0.5
    kernel, computed in float32 and normalised, no fixed point. Returns first, count, weights [out, ksize]."""
    scale = F32(F32(in_size) / F32(out_size))
    support = F32(2.0) * scale if scale >= 1.0 else F32(2.0)
    invscale = F32(1.0) / scale if scale >= 1.0 else F32(1.0)
    ksize = int(math.ceil(float(support))) * 2 + 1
    first = np.zeros(out_size, np.int64)
    count = np.zeros(out_size, np.int64)
    weights = np.zeros((out_size, ksize), F32)
    for o in range(out_size):
        center = F32(scale * F32(o + 0.5))
        lo = max(int(F32(center - support + F32(0.5))), 0)
        n = min(int(F32(center + support + F32(0.5))), in_size) - lo
        w = [F32(_bicubic(float(F32(F32(F32(j + lo) - center + F32(0.5)) * invscale)))) for j in range(n)]
        total = F32(0.0)
        for v in w:
            total = F32(total + v)
        for j, v in enumerate(w):
            weights[o, j] = F32(v / total) if total != 0 else v
        first[o], count[o] = lo, n
    return first, count, weights


def _resample_axis(src: np.ndarray, out_size: int, axis: int) -> np.ndarray:
    """One fixed-point pass along axis (0 rows, 1 columns) of [H, W, 3]; returns uint8 (rounded and clipped)."""
    in_size = src.shape[axis]
    first, count, weights = resample_coefficients(in_size, out_size)
    acc_shape = list(src.shape)
    acc_shape[axis] = out_size
    acc = np.full(acc_shape, 1 << (_PRECISION_BITS - 1), np.int64)
    s64 = src.astype(np.int64)
    shape = [1, 1, 1]
    shape[axis] = out_size
    for k in range(weights.shape[1]):
        idx = np.minimum(first + k, in_size - 1)
        w = np.where(k < count, weights[:, k], 0)
        acc += np.take(s64, idx, axis=axis) * w.reshape(shape)
    return np.clip(acc >> _PRECISION_BITS, 0, 255).astype(np.uint8)


def _resample_axis_float(src: np.ndarray, out_size: int, axis: int) -> np.ndarray:
    """One float32 pass (no rounding between passes)."""
    in_size = src.shape[axis]
    first, count, weights = float_coefficients(in_size, out_size)
    acc_shape = list(src.shape)
    acc_shape[axis] = out_size
    acc = np.zeros(acc_shape, F32)
    shape = [1, 1, 1]
    shape[axis] = out_size
    for k in range(weights.shape[1]):
        idx = np.minimum(first + k, in_size - 1)
        w = np.where(k < count, weights[:, k], F32(0)).astype(F32)
        acc += np.take(src, idx, axis=axis) * w.reshape(shape)
    return acc


def resize_bicubic(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Pillow's bicubic (mtmd's resize, and transformers' PIL-backend processor): horizontal pass then vertical,
    22-bit fixed-point weights, each pass rounded and clipped to uint8."""
    h, w = img.shape[:2]
    out = img
    if out_w != w:
        out = _resample_axis(out, out_w, 1)
    if out_h != h:
        out = _resample_axis(out, out_h, 0)
    return np.ascontiguousarray(out, dtype=np.uint8)


def resize_bicubic_float(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """torchvision's resize of a uint8 tensor with bicubic + antialias (transformers' default Qwen2VL processor):
    float32 horizontal then vertical pass, then clamp to [0, 255] and round half to even, once."""
    x = img.astype(F32)
    h, w = img.shape[:2]
    if out_w != w:
        x = _resample_axis_float(x, out_w, 1)
    if out_h != h:
        x = _resample_axis_float(x, out_h, 0)
    return np.rint(np.clip(x, F32(0), F32(255))).astype(np.uint8)


def resize_pad_ceil(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """mtmd's PAD_CEIL resize: scale to fit by the smaller ratio (float32), size = min(ceil(side * scale), target),
    then centre it on black (offset (target - size) / 2, integer division)."""
    h, w = img.shape[:2]
    if (w, h) == (target_w, target_h):
        return img.copy()
    scale = min(F32(F32(target_w) / F32(w)), F32(F32(target_h) / F32(h)))
    new_w = min(int(math.ceil(float(F32(F32(w) * scale)))), target_w)
    new_h = min(int(math.ceil(float(F32(F32(h) * scale)))), target_h)
    resized = resize_bicubic(img, new_w, new_h)
    out = np.zeros((target_h, target_w, 3), np.uint8)
    ox, oy = (target_w - new_w) // 2, (target_h - new_h) // 2
    out[oy:oy + new_h, ox:ox + new_w] = resized
    return out


def normalize(img: np.ndarray, mean, std) -> np.ndarray:
    """mtmd: uint8 [H, W, 3] -> float32 planar [3, H, W], (u / 255 - mean) / std, each step in float32."""
    x = img.astype(F32) / F32(255.0)
    x = (x - np.asarray(mean, F32)) / np.asarray(std, F32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def normalize_qwen(img: np.ndarray, mean, std) -> np.ndarray:
    """The original fast processor fuses rescale into normalize: (u - 255 mean) / (255 std) in float32."""
    m = (np.asarray(mean, F32) * F32(255.0)).astype(F32)
    s = (np.asarray(std, F32) * F32(255.0)).astype(F32)
    x = (img.astype(F32) - m) / s
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def alpha_composite_white(rgba: np.ndarray) -> np.ndarray:
    """RGBA uint8 over an opaque white background with Pillow's integer alpha_composite arithmetic (what
    transformers' convert_to_rgb does). Written out so the C++ encoder can mirror it; tested against Pillow."""
    src = rgba.astype(np.int64)
    a = src[..., 3:4]
    blend = 255 * (255 - a)
    outa255 = a * 255 + blend
    coef1 = np.where(outa255 > 0, a * 255 * 255 * 128 // np.maximum(outa255, 1), 0)
    coef2 = 255 * 128 - coef1
    tmp = src[..., :3] * coef1 + 255 * coef2 + (0x80 << 7)
    out = ((tmp >> 8) + tmp) >> 8 >> 7
    out = np.where(a == 0, 255, out)
    return out.astype(np.uint8)


# ------------------------------------------------------------------------------- patch order and positions

def merge_window_order(npx: int, npy: int, merge: int = 2) -> np.ndarray:
    """Row-major patch index for each position of the encoder's sequence: merge windows row-major, and inside a
    window dy outer, dx inner. Four consecutive rows are then one merged output token. (Same in both modes.)"""
    wy, wx, dy, dx = np.meshgrid(np.arange(npy // merge), np.arange(npx // merge), np.arange(merge),
                                 np.arange(merge), indexing="ij")
    return ((wy * merge + dy) * npx + wx * merge + dx).reshape(-1)


def interpolate_positions(table: np.ndarray, side: int, npx: int, npy: int) -> np.ndarray:
    """mtmd: the learned [side*side, C] table (row-major y * side + x) resized bilinearly with aligned corners to
    [npy * npx, C] row-major, float32 like ggml's upscale (source = i / ((n_out - 1) / (n_in - 1)))."""
    c = table.shape[1]
    grid = table.reshape(side, side, c)
    if npx == side and npy == side:
        return table.copy()

    def axis(n_out: int, n_in: int):
        sf = F32(n_out) / F32(n_in)
        if n_out > 1 and n_in > 1:
            sf = F32(F32(n_out - 1) / F32(n_in - 1))
        pos = (np.arange(n_out, dtype=F32) / sf).astype(F32)
        i0 = np.floor(pos).astype(np.int64)
        i0c, i1c = np.clip(i0, 0, n_in - 1), np.clip(i0 + 1, 0, n_in - 1)
        d = np.clip((pos - i0c.astype(F32)).astype(F32), F32(0), F32(1))
        return i0c, i1c, d

    y0, y1, dy = axis(npy, side)
    x0, x1, dx = axis(npx, side)
    dy = dy[:, None, None]
    dx = dx[None, :, None]
    one = F32(1)
    val = (grid[y0][:, x0] * (one - dx) * (one - dy) + grid[y0][:, x1] * dx * (one - dy)
           + grid[y1][:, x0] * (one - dx) * dy + grid[y1][:, x1] * dx * dy)
    return val.astype(F32).reshape(npy * npx, c)


def interpolate_positions_qwen(table: np.ndarray, side: int, npx: int, npy: int, order: np.ndarray) -> np.ndarray:
    """The original: per patch (in sequence order) two taps per axis at source = index * (side - 1) /
    max(size - 1, 1), hat weights, the 2-D weight w_row * w_col, summed over the four taps in float32."""
    rows, cols = order // npx, order % npx

    def taps(index: np.ndarray, size: int):
        src = (index.astype(F32) * F32(side - 1)).astype(F32) / F32(max(size - 1, 1))
        fl = np.floor(src).astype(F32)
        raw = fl.astype(np.int64)[:, None] + np.arange(2)[None, :]
        dist = np.abs(src[:, None] - fl[:, None] - np.arange(2, dtype=F32)[None, :]).astype(F32)
        return np.clip(raw, 0, side - 1), np.maximum(F32(1) - dist, F32(0)).astype(F32)

    ht, hw = taps(rows, npy)
    wt, ww = taps(cols, npx)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
    wgt = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4).astype(F32)
    out = table[idx[:, 0]] * wgt[:, 0:1]
    for k in range(1, 4):
        out = out + table[idx[:, k]] * wgt[:, k:k + 1]
    return out.astype(F32)


def rope_angles(ys: np.ndarray, xs: np.ndarray, head_dim: int, theta: float = 10000.0) -> np.ndarray:
    """mtmd (ggml-cuda): [N, head_dim / 2] angles. Pair k rotates channels (k, k + head_dim/2). The first quarter
    of the pairs turn with the row (y), the rest with the column (x):
        angle(k) = y * s^k  for k < head_dim/4,   x * s^(k - head_dim/4) otherwise,   s = theta^(-2 / (head_dim/2))"""
    half = head_dim // 2
    quarter = head_dim // 4
    s = np.power(F32(theta), F32(-2.0) / F32(half), dtype=F32)
    k = np.arange(half)
    p = np.where(k < quarter, k, k - quarter).astype(F32)
    freq = np.power(s, p, dtype=F32)
    pos = np.where(k[None, :] < quarter, ys[:, None], xs[:, None]).astype(F32)
    return (pos * freq[None, :]).astype(F32)


def rope_angles_qwen(ys: np.ndarray, xs: np.ndarray, head_dim: int, theta: float = 10000.0) -> np.ndarray:
    """The original axial RoPE: inv_freq = 1 / theta^(arange(0, d, 2) / d) with d = head_dim / 2 (float32), angles
    row * inv_freq then column * inv_freq, concatenated: the same layout as rope_angles, frequencies rounded once
    differently (last-bit)."""
    d = head_dim // 2
    inv = (F32(1.0) / np.power(F32(theta), (np.arange(0, d, 2, dtype=F32) / F32(d)).astype(F32), dtype=F32)).astype(F32)
    fy = ys.astype(F32)[:, None] * inv[None, :]
    fx = xs.astype(F32)[:, None] * inv[None, :]
    return np.concatenate([fy, fx], axis=1).astype(F32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x [N, heads, head_dim]; cos, sin [N, head_dim/2]. Pairs (k, k + head_dim/2)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(F32)


# ------------------------------------------------------------------------------------------------------- maths

def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True, dtype=F32)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True, dtype=F32)
    return (xc * (F32(1.0) / np.sqrt(var + F32(eps))) * w + b).astype(F32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """The tanh approximation (torch "gelu_pytorch_tanh", ggml_gelu), exact float32."""
    c = F32(0.79788456080286535587989211986876)
    a = F32(0.044715)
    return (F32(0.5) * x * (F32(1.0) + np.tanh(c * x * (F32(1.0) + a * x * x)))).astype(F32)


_ERF = np.frompyfunc(math.erf, 1, 1)


def gelu_erf(x: np.ndarray) -> np.ndarray:
    """The exact GELU (torch nn.GELU()): 0.5 x (1 + erf(x / sqrt 2)); erf in double, then float32."""
    e = _ERF(x.astype(np.float64) * (1.0 / math.sqrt(2.0))).astype(np.float64)
    return (F32(0.5) * x * (F32(1.0) + e.astype(F32))).astype(F32)


GELU = {"tanh": gelu_tanh, "erf": gelu_erf}


def softmax_rows(s: np.ndarray) -> np.ndarray:
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s, dtype=F32)
    return (e / e.sum(axis=-1, keepdims=True, dtype=F32)).astype(F32)


# ------------------------------------------------------------------------------------------------------- model

@dataclass
class Mode:
    """Everything that differs between the original and mtmd (README: "Differences")."""
    name: str = "qwen"
    resize: str = "torch"       # qwen: "torch" (default fast processor) or "pil"; mtmd always Pillow + PAD_CEIL
    vit_gelu: str = "tanh"      # the ViT MLP: config hidden_act "gelu_pytorch_tanh" (tanh) in both
    merger_gelu: str = "erf"    # original nn.GELU() (erf); mtmd tanh
    eps: float | None = 1e-6    # original: 1e-6 in code; mtmd: the GGUF value (None)

    @staticmethod
    def make(name: str, resize: str = "torch", vit_gelu: str = "tanh") -> "Mode":
        if name == "qwen":
            return Mode("qwen", resize, vit_gelu, "erf", 1e-6)
        if name == "mtmd":
            return Mode("mtmd", "pil-pad", "tanh", "tanh", None)
        raise ValueError(f"mode {name!r}")


@dataclass
class Block:
    ln1_w: np.ndarray
    ln1_b: np.ndarray
    qkv_w: np.ndarray        # [3C, C]: rows 0..C-1 Q, then K, then V; each head's head_dim rows contiguous
    qkv_b: np.ndarray
    out_w: np.ndarray        # [C, C]
    out_b: np.ndarray
    ln2_w: np.ndarray
    ln2_b: np.ndarray
    up_w: np.ndarray         # [FFN, C]
    up_b: np.ndarray
    down_w: np.ndarray       # [C, FFN]
    down_b: np.ndarray


@dataclass
class Weights:
    patch_w0: np.ndarray     # [C, 3 * p * p]   (out, channel, ky, kx), temporal frame 0
    patch_w1: np.ndarray     # frame 1
    patch_b: np.ndarray
    pos: np.ndarray          # [side*side, C]
    blocks: list[Block] = field(default_factory=list)
    post_w: np.ndarray | None = None
    post_b: np.ndarray | None = None
    mm0_w: np.ndarray | None = None   # [4C, 4C]
    mm0_b: np.ndarray | None = None
    mm2_w: np.ndarray | None = None   # [P, 4C]
    mm2_b: np.ndarray | None = None

    @staticmethod
    def from_gguf(g: GGUFFile, cfg: VisionConfig) -> "Weights":
        t = g.tensor
        kdim = 3 * cfg.patch * cfg.patch
        w = Weights(patch_w0=t("v.patch_embd.weight").reshape(cfg.width, kdim),
                    patch_w1=t("v.patch_embd.weight.1").reshape(cfg.width, kdim),
                    patch_b=t("v.patch_embd.bias"), pos=t("v.position_embd.weight"))
        for i in range(cfg.blocks):
            p = f"v.blk.{i}."
            w.blocks.append(Block(t(p + "ln1.weight"), t(p + "ln1.bias"), t(p + "attn_qkv.weight"),
                                  t(p + "attn_qkv.bias"), t(p + "attn_out.weight"), t(p + "attn_out.bias"),
                                  t(p + "ln2.weight"), t(p + "ln2.bias"), t(p + "ffn_up.weight"),
                                  t(p + "ffn_up.bias"), t(p + "ffn_down.weight"), t(p + "ffn_down.bias")))
        w.post_w, w.post_b = t("v.post_ln.weight"), t("v.post_ln.bias")
        w.mm0_w, w.mm0_b = t("mm.0.weight"), t("mm.0.bias")
        w.mm2_w, w.mm2_b = t("mm.2.weight"), t("mm.2.bias")
        return w


@dataclass
class Prepared:
    resized: np.ndarray
    pixels: np.ndarray       # [3, H, W]
    npx: int
    npy: int

    @property
    def nx(self) -> int:
        return self.npx // 2

    @property
    def ny(self) -> int:
        return self.npy // 2


class VisionReference:
    """The whole encoder in one mode. `stages`, when given a dict, receives every intermediate array by name."""

    def __init__(self, cfg: VisionConfig, weights: Weights, mode: Mode | None = None):
        self.cfg, self.w = cfg, weights
        self.mode = mode or Mode.make("qwen")

    @staticmethod
    def load(mmproj: str, mode: Mode | None = None) -> "VisionReference":
        g = GGUFFile(mmproj)
        cfg = VisionConfig.from_gguf(g)
        return VisionReference(cfg, Weights.from_gguf(g, cfg), mode)

    @property
    def eps(self) -> float:
        return self.cfg.eps if self.mode.eps is None else self.mode.eps

    # -- stages
    def preprocess(self, rgb: np.ndarray, min_pixels: int, max_pixels: int) -> Prepared:
        """Budget in pixels of the resized picture (tokens * (patch * merge)^2)."""
        cfg = self.cfg
        factor = cfg.patch * cfg.merge
        if self.mode.name == "qwen":
            h, w = smart_resize_qwen(rgb.shape[0], rgb.shape[1], factor, min_pixels, max_pixels)
            resize = resize_bicubic_float if self.mode.resize == "torch" else resize_bicubic
            resized = resize(rgb, w, h)
            pixels = normalize_qwen(resized, cfg.mean, cfg.std)
        else:
            w, h = choose_size(rgb.shape[1], rgb.shape[0], min_pixels // factor ** 2, max_pixels // factor ** 2,
                               cfg.patch, cfg.merge)
            resized = resize_pad_ceil(rgb, w, h)
            pixels = normalize(resized, cfg.mean, cfg.std)
        return Prepared(resized, pixels, w // cfg.patch, h // cfg.patch)

    def patch_embed(self, prep: Prepared, order: np.ndarray) -> np.ndarray:
        p, (npx, npy) = self.cfg.patch, (prep.npx, prep.npy)
        x = prep.pixels.reshape(3, npy, p, npx, p).transpose(1, 3, 0, 2, 4).reshape(npy * npx, 3 * p * p)
        x = x[order]
        y0 = x @ self.w.patch_w0.T          # the two temporal kernels, each over the same still picture
        y1 = x @ self.w.patch_w1.T
        return ((y0 + y1) + self.w.patch_b).astype(F32)

    def positions(self, prep: Prepared, order: np.ndarray) -> np.ndarray:
        if self.mode.name == "qwen":
            return interpolate_positions_qwen(self.w.pos, self.cfg.pos_side, prep.npx, prep.npy, order)
        return interpolate_positions(self.w.pos, self.cfg.pos_side, prep.npx, prep.npy)[order]

    def rope(self, prep: Prepared, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fn = rope_angles_qwen if self.mode.name == "qwen" else rope_angles
        ang = fn(order // prep.npx, order % prep.npx, self.cfg.head_dim, self.cfg.rope_theta)
        return np.cos(ang).astype(F32), np.sin(ang).astype(F32)

    def block(self, x: np.ndarray, b: Block, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        n, c, hd, nh = x.shape[0], cfg.width, cfg.head_dim, cfg.heads
        h = layer_norm(x, b.ln1_w, b.ln1_b, self.eps)
        qkv = (h @ b.qkv_w.T + b.qkv_b).astype(F32)
        q = apply_rope(qkv[:, :c].reshape(n, nh, hd), cos, sin)
        k = apply_rope(qkv[:, c:2 * c].reshape(n, nh, hd), cos, sin)
        v = qkv[:, 2 * c:].reshape(n, nh, hd)
        scale = F32(1.0 / math.sqrt(hd))
        att = np.empty((n, nh, hd), F32)
        for head in range(nh):
            s = (q[:, head] @ k[:, head].T) * scale
            att[:, head] = softmax_rows(s.astype(F32)) @ v[:, head]
        x = (x + (att.reshape(n, c) @ b.out_w.T + b.out_b)).astype(F32)
        h = layer_norm(x, b.ln2_w, b.ln2_b, self.eps)
        h = GELU[self.mode.vit_gelu]((h @ b.up_w.T + b.up_b).astype(F32))
        return (x + (h @ b.down_w.T + b.down_b)).astype(F32)

    def merger(self, x: np.ndarray, stages: dict | None = None) -> np.ndarray:
        x = layer_norm(x, self.w.post_w, self.w.post_b, self.eps)
        if stages is not None:
            stages["post_ln"] = x
        m = x.reshape(x.shape[0] // 4, 4 * x.shape[1])      # four consecutive (one window) rows side by side
        hid = GELU[self.mode.merger_gelu]((m @ self.w.mm0_w.T + self.w.mm0_b).astype(F32))
        if stages is not None:
            stages["merger_hidden"] = hid
        return (hid @ self.w.mm2_w.T + self.w.mm2_b).astype(F32)

    # -- whole
    def encode(self, rgb: np.ndarray, min_tokens: int = DEFAULT_TOKENS, max_tokens: int = DEFAULT_TOKENS,
               stages: dict | None = None, max_blocks: int | None = None, min_pixels: int | None = None,
               max_pixels: int | None = None) -> tuple[np.ndarray, int, int]:
        """rgb uint8 [H, W, 3] -> (vectors [nx*ny, P], nx, ny). Budget in tokens, or in pixels when given."""
        f = self.cfg.patch * self.cfg.merge
        lo = min_pixels if min_pixels is not None else min_tokens * f * f
        hi = max_pixels if max_pixels is not None else max_tokens * f * f
        prep = self.preprocess(rgb, lo, hi)
        order = merge_window_order(prep.npx, prep.npy, self.cfg.merge)
        pe = self.patch_embed(prep, order)
        pos = self.positions(prep, order)
        x = (pe + pos).astype(F32)
        if stages is not None:
            stages.update(rgb=rgb, resized=prep.resized, pixels=prep.pixels, patch_embed=pe, pos_embed=pos, embed=x)
        cos, sin = self.rope(prep, order)
        n_blocks = len(self.w.blocks) if max_blocks is None else min(max_blocks, len(self.w.blocks))
        for i in range(n_blocks):
            x = self.block(x, self.w.blocks[i], cos, sin)
            if stages is not None:
                stages[f"block_{i:02d}"] = x
        out = self.merger(x, stages)
        if stages is not None:
            stages["output"] = out
        return out, prep.nx, prep.ny


# -------------------------------------------------------------------------------------------------------- SVE1

SVE1_MAGIC = 0x31455653


def write_sve1(path: str | os.PathLike, vectors: np.ndarray, nx: int, ny: int) -> None:
    n, n_embd = vectors.shape
    if n != nx * ny:
        raise ValueError(f"{n} vectors for a {nx} x {ny} grid")
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", SVE1_MAGIC, n, nx, ny, n_embd))
        f.write(np.ascontiguousarray(vectors, dtype="<f4").tobytes())


def read_sve1(path: str | os.PathLike) -> tuple[np.ndarray, int, int]:
    """One record (the encoder writes one per file) -> (vectors [n, n_embd], nx, ny)."""
    raw = Path(path).read_bytes()
    magic, n, nx, ny, n_embd = struct.unpack_from("<5i", raw, 0)
    if magic != SVE1_MAGIC:
        raise ValueError(f"{path}: not an SVE1 record")
    if n != nx * ny or len(raw) < 20 + 4 * n * n_embd:
        raise ValueError(f"{path}: inconsistent SVE1 header")
    v = np.frombuffer(raw, dtype="<f4", count=n * n_embd, offset=20).astype(F32).reshape(n, n_embd)
    return v, nx, ny



# --------------------------------------------------------------------------------------------------------- CLI

def load_rgb(path: str, mode: str = "qwen") -> np.ndarray:
    """Decode with Pillow to uint8 RGB.
    qwen: transparency composited on white (transformers' convert_to_rgb, Pillow alpha_composite).
    mtmd: alpha dropped, as stb_image does with 3 channels.
    PNG decodes match stb_image exactly; JPEG does not (different IDCT/upsampling): compare JPEGs through
    --rgb-npy with the exe's rgb.npy dump."""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        if mode == "qwen":
            if "A" in im.getbands() or im.info.get("transparency") is not None:
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8).copy()
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            a = np.asarray(im, dtype=np.uint32)
            g = (a >> 8).astype(np.uint8) if im.mode.startswith("I;16") else np.clip(a, 0, 255).astype(np.uint8)
            return np.repeat(g[:, :, None], 3, axis=2)
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=f"Token budget: default min = max = {DEFAULT_TOKENS} merged tokens (1 token = 32x32 px). "
               f"mtmd's own defaults: {MTMD_DEFAULT_TOKENS[0]}..{MTMD_DEFAULT_TOKENS[1]} tokens. transformers' "
               f"Qwen2VLImageProcessor class defaults: min_pixels {QWEN_PROCESSOR_CLASS_PIXELS[0]}, max_pixels "
               f"{QWEN_PROCESSOR_CLASS_PIXELS[1]} (a checkpoint's preprocessor_config.json overrides them; this model's "
               "is not on this PC).")
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("qwen", "mtmd"), default="qwen")
    ap.add_argument("--min-tokens", type=int, default=DEFAULT_TOKENS)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_TOKENS)
    ap.add_argument("--min-pixels", type=int, help="budget in pixels (overrides --min-tokens)")
    ap.add_argument("--max-pixels", type=int, help="budget in pixels (overrides --max-tokens)")
    ap.add_argument("--resize", choices=("torch", "pil"), default="torch",
                    help="qwen mode: transformers' default (torchvision) processor or its PIL-backend processor")
    ap.add_argument("--vit-gelu", choices=("tanh", "erf"), default="tanh",
                    help="qwen mode: the ViT MLP activation (config hidden_act; Qwen3-VL ships gelu_pytorch_tanh)")
    ap.add_argument("--stages-dir", help="write every stage as <name>.npy here")
    ap.add_argument("--rgb-npy", help="use this uint8 [H, W, 3] array (e.g. the exe's rgb.npy) instead of decoding")
    ap.add_argument("--max-blocks", type=int, help="debug: stop after this many ViT blocks")
    ap.add_argument("--threads", type=int, help="BLAS threads (set before numpy loads)")
    a = ap.parse_args(argv)
    rgb = np.load(a.rgb_npy) if a.rgb_npy else load_rgb(a.image, a.mode)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        print("ERR the picture must be uint8 [H, W, 3]", file=sys.stderr)
        return 1
    model = VisionReference.load(a.mmproj, Mode.make(a.mode, a.resize, a.vit_gelu))
    stages: dict | None = {} if a.stages_dir else None
    out, nx, ny = model.encode(rgb, a.min_tokens, a.max_tokens, stages, a.max_blocks, a.min_pixels, a.max_pixels)
    write_sve1(a.out, out, nx, ny)
    if stages is not None:
        d = Path(a.stages_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in stages.items():
            np.save(d / f"{name}.npy", arr)
    print(f"OK {out.shape[0]} {nx} {ny} mode={a.mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
