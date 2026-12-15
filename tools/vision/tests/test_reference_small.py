"""Fast checks of tools/vision/reference.py on tiny synthetic inputs (no real model; seconds, one core).

    python -m unittest discover -s tools/vision/tests -v
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reference as ref  # noqa: E402

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


class GridSelection(unittest.TestCase):
    """choose_size: the fixed limits are min = max = 1024 merged tokens (1,048,576 px at 32 px per token side)."""

    def test_square_on_the_limit_is_kept(self):
        self.assertEqual(ref.choose_size(1024, 1024, 1024, 1024), (1024, 1024))

    def test_large_square_shrinks_by_floor(self):
        self.assertEqual(ref.choose_size(2048, 2048, 1024, 1024), (1024, 1024))
        # 3000 x 2000: beta = sqrt(6e6 / 1048576) = 2.392; 1254.0 -> 1248, 836.0 -> 832; 39 x 26 = 1014 tokens
        self.assertEqual(ref.choose_size(3000, 2000, 1024, 1024), (1248, 832))

    def test_small_picture_grows_by_ceil(self):
        # 1000 x 700 rounds to 992 x 704 (698,368 px < min): beta = sqrt(1048576 / 700000) = 1.2239;
        # 1223.9 -> 1248, 856.7 -> 864; 39 x 27 = 1053 tokens (not exactly 1024)
        w, h = ref.choose_size(1000, 700, 1024, 1024)
        self.assertEqual((w, h), (1248, 864))
        self.assertEqual((w // 32) * (h // 32), 1053)

    def test_alignment_and_bounds(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            w, h = (int(v) for v in rng.integers(1, 5000, size=2))
            tw, th = ref.choose_size(w, h, 1024, 1024)
            self.assertEqual(tw % 32, 0)
            self.assertEqual(th % 32, 0)
            self.assertGreaterEqual(min(tw, th), 32)

    def test_default_limits(self):
        # projector defaults 8 .. 4096 tokens: a 64 x 64 picture (4 tokens) grows; a 512 x 512 one stays
        w, h = ref.choose_size(64, 64, 8, 4096)
        self.assertGreaterEqual((w // 32) * (h // 32), 8)
        self.assertEqual(ref.choose_size(512, 512, 8, 4096), (512, 512))

    def test_zero_size(self):
        self.assertEqual(ref.choose_size(0, 10, 1024, 1024), (0, 0))


class Resize(unittest.TestCase):

    def test_constant_picture_stays_constant(self):
        img = np.full((9, 7, 3), 77, np.uint8)
        for w, h in ((13, 11), (3, 4), (7, 20)):
            out = ref.resize_bicubic(img, w, h)
            self.assertEqual(out.shape, (h, w, 3))
            self.assertTrue((out == 77).all())

    def test_coefficients_sum_to_one_in_fixed_point(self):
        for n_in, n_out in ((5, 13), (50, 17), (1, 4), (4, 1)):
            first, count, weights = ref.resample_coefficients(n_in, n_out)
            self.assertTrue((first >= 0).all())
            self.assertTrue((first + count <= n_in).all())
            sums = weights.sum(axis=1)
            self.assertTrue((np.abs(sums - (1 << 22)) <= weights.shape[1]).all())

    def test_tiny_upscale_by_hand(self):
        # 2 -> 4 px horizontally: output centres at 0.25, 0.75, 1.25, 1.75 input px. The kernel is cut at the
        # edges and renormalised, so the outer outputs keep the edge values; the inner two mirror each other.
        img = np.array([[[0, 0, 0], [255, 255, 255]]], np.uint8)
        out = ref.resize_bicubic(img, 4, 1)[0, :, 0]
        self.assertEqual(out[0], 0)
        self.assertEqual(out[3], 255)
        self.assertTrue(out[1] < out[2])
        self.assertEqual(int(out[1]) + int(out[2]), 255)          # symmetric kernel

    @unittest.skipIf(Image is None, "Pillow not installed")
    def test_matches_pillow_bicubic(self):
        # mtmd's resize is Pillow's Resample.c algorithm: the results are byte-identical
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(23, 31, 3), dtype=np.uint8)
        for w, h in ((47, 61), (13, 9), (31, 50), (64, 23), (5, 5)):
            ours = ref.resize_bicubic(img, w, h)
            theirs = np.asarray(Image.fromarray(img).resize((w, h), Image.BICUBIC))
            self.assertTrue(np.array_equal(ours, theirs), f"{w}x{h}")

    def test_pad_ceil_centres_on_black(self):
        img = np.full((1, 3, 3), 255, np.uint8)               # 3 x 1 white strip into 32 x 32
        out = ref.resize_pad_ceil(img, 32, 32)
        rows = np.where(out[:, :, 0].max(axis=1) > 0)[0]
        self.assertEqual(out.shape, (32, 32, 3))
        self.assertEqual(rows[0], (32 - 11) // 2)              # ceil(1 * 10.666667) = 11 rows of picture
        self.assertEqual(len(rows), 11)
        self.assertTrue((out[:rows[0]] == 0).all())

    def test_normalize_layout_and_values(self):
        img = np.zeros((2, 3, 3), np.uint8)
        img[..., 0] = 255
        img[1, 2, 2] = 51
        x = ref.normalize(img, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.assertEqual(x.shape, (3, 2, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue((x[0] == 1.0).all())
        self.assertAlmostEqual(float(x[2, 1, 2]), (51 / 255 - 0.5) / 0.5, places=6)
        self.assertEqual(float(x[1, 0, 0]), -1.0)


class MergeOrder(unittest.TestCase):

    def test_small_grid_by_hand(self):
        # 4 x 4 patches: window (0,0) = 0,1,4,5; window (1,0) = 2,3,6,7; then the second window row
        self.assertEqual(ref.merge_window_order(4, 4).tolist(),
                         [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])

    def test_matches_ggml_permute_chain(self):
        # the qwen3vl graph's reshape/permute sequence, replayed in numpy (ggml [ne0, ne1, ...] = numpy reversed)
        npx, npy, c = 6, 4, 3
        x = np.arange(npy * npx * c).reshape(npy, npx, c)            # ggml [c, w, h]
        y = x.reshape(npy, npx // 2, 2 * c)                           # cont_4d(2c, w/2, h)
        y = y.reshape(npy // 2, 2, npx // 2, 2 * c)                   # reshape_4d(2c, w/2, 2, h/2)
        y = y.transpose(0, 2, 1, 3)                                   # permute(0, 2, 1, 3)
        y = y.reshape(-1, c)                                          # cont_3d(c, w*h)
        order = ref.merge_window_order(npx, npy)
        self.assertTrue(np.array_equal(y, x.reshape(-1, c)[order]))

    def test_merged_token_grid(self):
        # merged token i (four consecutive rows) covers patches of window (i % nx, i / nx)
        npx, npy = 8, 6
        order = ref.merge_window_order(npx, npy)
        nx = npx // 2
        for i in range(order.size // 4):
            win = order[4 * i:4 * i + 4]
            ys, xs = win // npx, win % npx
            self.assertTrue((ys // 2 == i // nx).all() and (xs // 2 == i % nx).all())


class Rope(unittest.TestCase):

    def test_angle_layout(self):
        hd = 72
        ang = ref.rope_angles(np.array([3]), np.array([5]), hd)[0]
        self.assertEqual(ang.shape, (36,))
        s = np.float32(10000.0) ** (np.float32(-2.0) / np.float32(36))
        self.assertAlmostEqual(float(ang[0]), 3.0, places=6)          # pairs 0..17 follow the row
        self.assertAlmostEqual(float(ang[18]), 5.0, places=6)         # pairs 18..35 follow the column
        self.assertAlmostEqual(float(ang[1]), 3.0 * float(s), places=5)
        self.assertAlmostEqual(float(ang[19]), 5.0 * float(s), places=5)
        only_y = ref.rope_angles(np.array([2]), np.array([0]), hd)[0]
        self.assertTrue((only_y[18:] == 0).all() and (only_y[:18] != 0).all())

    def test_pairs_are_k_and_k_plus_half(self):
        hd, half = 8, 4
        ang = np.array([[0.3, 0.5, 0.7, 1.1]], np.float32)
        cos, sin = np.cos(ang), np.sin(ang)
        for k in range(half):
            e = np.zeros((1, 1, hd), np.float32)
            e[0, 0, k] = 1.0
            out = ref.apply_rope(e, cos, sin)[0, 0]
            expect = np.zeros(hd, np.float32)
            expect[k], expect[k + half] = cos[0, k], sin[0, k]
            np.testing.assert_allclose(out, expect, atol=1e-7)

    def test_relative_positions(self):
        # q.k after RoPE depends only on the position difference, separately in y and x
        rng = np.random.default_rng(3)
        q = rng.standard_normal((1, 1, 16)).astype(np.float32)
        k = rng.standard_normal((1, 1, 16)).astype(np.float32)

        def dot(pq, pk):
            aq = ref.rope_angles(np.array([pq[0]]), np.array([pq[1]]), 16)
            ak = ref.rope_angles(np.array([pk[0]]), np.array([pk[1]]), 16)
            return float((ref.apply_rope(q, np.cos(aq), np.sin(aq)) * ref.apply_rope(k, np.cos(ak), np.sin(ak))).sum())

        self.assertAlmostEqual(dot((1, 2), (4, 7)), dot((11, 5), (14, 10)), places=4)
        self.assertNotAlmostEqual(dot((1, 2), (4, 7)), dot((1, 2), (7, 4)), places=3)


class Positions(unittest.TestCase):

    def test_same_size_returns_the_table(self):
        t = np.arange(16 * 2, dtype=np.float32).reshape(16, 2)
        self.assertTrue(np.array_equal(ref.interpolate_positions(t, 4, 4, 4), t))

    def test_aligned_corners_reproduce_a_plane(self):
        side = 4
        yy, xx = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        t = np.stack([yy * 10.0 + xx, -xx * 2.0], axis=-1).reshape(side * side, 2).astype(np.float32)
        out = ref.interpolate_positions(t, side, 7, 5).reshape(5, 7, 2)
        # corners land exactly on the table's corners; inside, a plane stays a plane
        self.assertEqual(out[0, 0, 0], t[0, 0])
        self.assertAlmostEqual(float(out[4, 6, 0]), float(t[-1, 0]), places=4)
        gy, gx = np.meshgrid(np.arange(5) * 3 / 4, np.arange(7) * 3 / 6, indexing="ij")
        np.testing.assert_allclose(out[..., 0], gy * 10 + gx, atol=1e-4)
        np.testing.assert_allclose(out[..., 1], -gx * 2, atol=1e-4)


class Files(unittest.TestCase):

    def test_sve1_round_trip(self):
        v = np.random.default_rng(0).standard_normal((6, 5)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.sve1"
            ref.write_sve1(p, v, 3, 2)
            raw = p.read_bytes()
            self.assertEqual(raw[:4], b"SVE1")
            self.assertEqual(len(raw), 20 + 6 * 5 * 4)
            back, nx, ny = ref.read_sve1(p)
            self.assertEqual((nx, ny), (3, 2))
            self.assertTrue(np.array_equal(back, v))
            with self.assertRaises(ValueError):
                ref.write_sve1(p, v, 2, 2)

    def test_bf16_conversion(self):
        x = np.array([1.0, -2.5, 3.140625, 1e-3, 65504.0, 1.00390625], np.float32)
        bits = ref.f32_to_bf16_bits(x)
        back = ref.bf16_to_f32(bits)
        self.assertEqual(float(back[0]), 1.0)
        self.assertEqual(float(back[1]), -2.5)
        self.assertEqual(float(back[2]), 3.140625)
        self.assertEqual(float(back[5]), 1.0)                     # tie to even
        self.assertTrue(np.all(np.abs(back - x) <= np.abs(x) * 2 ** -8))

    def test_gguf_round_trip(self):
        rng = np.random.default_rng(5)
        a = rng.standard_normal((3, 4)).astype(np.float32)
        b = rng.standard_normal((2, 5)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.gguf"
            ref.write_gguf(p, {"clip.projector_type": "qwen3vl_merger", "clip.vision.image_mean": [0.5, 0.5, 0.5],
                               "clip.use_gelu": True, "n": 7},
                           {"a": (a, ref.GGML_F32), "b": (b, ref.GGML_BF16)})
            g = ref.GGUFFile(p)
            self.assertEqual(g.meta["clip.projector_type"], "qwen3vl_merger")
            self.assertEqual(g.meta["n"], 7)
            self.assertIs(g.meta["clip.use_gelu"], True)
            self.assertEqual(g.tensors["a"].dims, [4, 3])
            self.assertTrue(np.array_equal(g.tensor("a"), a))
            np.testing.assert_allclose(g.tensor("b"), b, rtol=2 ** -8)
            self.assertEqual(g.data_start % 32, 0)
            del g


def tiny_model(path: Path, rng: np.random.Generator) -> ref.VisionConfig:
    """A 2-block encoder: width 16, 2 heads of 8, FFN 24, 4-px patches, 4 x 4 position table, output 8."""
    cfg = ref.VisionConfig(image_size=16, patch=4, width=16, ffn=24, blocks=2, heads=2, eps=1e-6, merge=2,
                           proj_dim=8, pos_side=4)
    c, f, p = cfg.width, cfg.ffn, cfg.patch

    def r(*shape, s=0.2):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    t = {"v.patch_embd.weight": (r(c, 3, p, p), ref.GGML_F32), "v.patch_embd.weight.1": (r(c, 3, p, p), ref.GGML_F32),
         "v.patch_embd.bias": (r(c), ref.GGML_F32), "v.position_embd.weight": (r(16, c), ref.GGML_F32)}
    for i in range(cfg.blocks):
        pre = f"v.blk.{i}."
        t.update({pre + "ln1.weight": (1 + r(c), ref.GGML_F32), pre + "ln1.bias": (r(c), ref.GGML_F32),
                  pre + "attn_qkv.weight": (r(3 * c, c), ref.GGML_BF16), pre + "attn_qkv.bias": (r(3 * c), ref.GGML_F32),
                  pre + "attn_out.weight": (r(c, c), ref.GGML_BF16), pre + "attn_out.bias": (r(c), ref.GGML_F32),
                  pre + "ln2.weight": (1 + r(c), ref.GGML_F32), pre + "ln2.bias": (r(c), ref.GGML_F32),
                  pre + "ffn_up.weight": (r(f, c), ref.GGML_BF16), pre + "ffn_up.bias": (r(f), ref.GGML_F32),
                  pre + "ffn_down.weight": (r(c, f), ref.GGML_BF16), pre + "ffn_down.bias": (r(c), ref.GGML_F32)})
    t.update({"v.post_ln.weight": (1 + r(c), ref.GGML_F32), "v.post_ln.bias": (r(c), ref.GGML_F32),
              "mm.0.weight": (r(4 * c, 4 * c), ref.GGML_BF16), "mm.0.bias": (r(4 * c), ref.GGML_F32),
              "mm.2.weight": (r(8, 4 * c), ref.GGML_BF16), "mm.2.bias": (r(8), ref.GGML_F32)})
    meta = {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger", "clip.use_gelu": True,
            "clip.vision.image_size": 16, "clip.vision.patch_size": p, "clip.vision.embedding_length": c,
            "clip.vision.feed_forward_length": f, "clip.vision.block_count": cfg.blocks,
            "clip.vision.attention.head_count": cfg.heads, "clip.vision.attention.layer_norm_epsilon": 1e-6,
            "clip.vision.projection_dim": 8, "clip.vision.spatial_merge_size": 2,
            "clip.vision.image_mean": [0.5, 0.5, 0.5], "clip.vision.image_std": [0.5, 0.5, 0.5],
            "clip.vision.is_deepstack_layers": [False, False]}
    ref.write_gguf(path, meta, t)
    return cfg


class TinyEndToEnd(unittest.TestCase):

    def test_tiny_model_runs_and_records_stages(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.gguf"
            tiny_model(p, rng)
            model = ref.VisionReference.load(str(p))
            self.assertEqual(model.cfg.head_dim, 8)
            img = rng.integers(0, 256, size=(13, 21, 3), dtype=np.uint8)
            stages: dict = {}
            # tokens are 8 px a side here (patch 4, merge 2): 6 .. 6 tokens
            out, nx, ny = model.encode(img, 6, 6, stages)
            self.assertEqual(out.shape, (nx * ny, 8))
            self.assertEqual(stages["pixels"].shape, (3, ny * 8, nx * 8))
            n = (nx * 2) * (ny * 2)
            for name in ("patch_embed", "pos_embed", "embed", "block_00", "block_01", "post_ln"):
                self.assertEqual(stages[name].shape, (n, 16), name)
            self.assertEqual(stages["merger_hidden"].shape, (nx * ny, 64))
            self.assertTrue(np.isfinite(out).all())
            again, _, _ = model.encode(img, 6, 6)
            self.assertTrue(np.array_equal(out, again))
            sve = Path(d) / "o.sve1"
            ref.write_sve1(sve, out, nx, ny)
            back, bx, by = ref.read_sve1(sve)
            self.assertEqual((bx, by), (nx, ny))
            self.assertTrue(np.array_equal(back, out))

    def test_patch_embedding_is_a_strided_convolution(self):
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.gguf"
            tiny_model(p, rng)
            model = ref.VisionReference.load(str(p))
            img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
            prep = model.preprocess(img, 4 * 64, 4 * 64)        # pixels: 4 tokens of 8 x 8 px
            order = ref.merge_window_order(prep.npx, prep.npy)
            pe = model.patch_embed(prep, order)
            # patch at row-major (y=1, x=2) by explicit convolution sums
            y, x, ps = 1, 2, 4
            patch = prep.pixels[:, y * ps:(y + 1) * ps, x * ps:(x + 1) * ps]
            w0 = model.w.patch_w0.reshape(16, 3, ps, ps)
            w1 = model.w.patch_w1.reshape(16, 3, ps, ps)
            expect = (w0 * patch).sum(axis=(1, 2, 3)) + (w1 * patch).sum(axis=(1, 2, 3)) + model.w.patch_b
            seq = int(np.where(order == y * prep.npx + x)[0][0])
            np.testing.assert_allclose(pe[seq], expect, rtol=1e-5, atol=1e-5)


class QwenGrid(unittest.TestCase):
    """smart_resize_qwen follows transformers' qwen2_vl smart_resize (double, round half to even, no max())."""

    def test_agrees_with_mtmd_away_from_ties(self):
        rng = np.random.default_rng(21)
        lo, hi = ref.token_pixels(1024), ref.token_pixels(1024)
        for _ in range(300):
            w, h = (int(v) for v in rng.integers(40, 5000, size=2))
            if max(w, h) / min(w, h) > 200:
                continue
            qh, qw = ref.smart_resize_qwen(h, w, 32, lo, hi)
            self.assertEqual(qh % 32, 0)
            self.assertEqual(qw % 32, 0)
            mw, mh = ref.choose_size(w, h, 1024, 1024)
            ties = any(abs((s / 32) % 1 - 0.5) < 1e-9 for s in (w, h))
            if not ties:
                self.assertEqual((qw, qh), (mw, mh), f"{w}x{h}")

    def test_half_tie_rounds_to_even(self):
        # 80 / 32 = 2.5: Python round -> 2 (64 px); mtmd rounds half away -> 3 (96 px). Wide limits keep it.
        self.assertEqual(ref.smart_resize_qwen(80, 80, 32, 32 * 32, 10 ** 9), (64, 64))
        self.assertEqual(ref.choose_size(80, 80, 1, 10 ** 6), (96, 96))
        # 112 / 32 = 3.5 -> 4 in both
        self.assertEqual(ref.smart_resize_qwen(112, 112, 32, 32 * 32, 10 ** 9), (128, 128))

    def test_side_under_half_factor(self):
        # a 10 px side rounds to 0 in the original (mtmd keeps 32); the product 0 < min, so the min branch grows it
        h, w = ref.smart_resize_qwen(10, 600, 32, 32 * 32 * 4, 10 ** 9)
        self.assertGreaterEqual(h, 32)
        self.assertGreaterEqual(h * w, 32 * 32 * 4)

    def test_aspect_over_200_raises(self):
        with self.assertRaises(ValueError):
            ref.smart_resize_qwen(10, 2010, 32, 1024, 10 ** 9)
        ref.smart_resize_qwen(10, 2000, 32, 1024, 10 ** 9)           # exactly 200 is allowed

    def test_fixed_budget(self):
        # With 1,024 tokens min = max: 1000 x 700 grows to 39 x 27 tokens in both rules
        self.assertEqual(ref.smart_resize_qwen(700, 1000, 32, ref.token_pixels(1024), ref.token_pixels(1024)),
                         (864, 1248))

    def test_processor_class_defaults_reported(self):
        self.assertEqual(ref.QWEN_PROCESSOR_CLASS_PIXELS, (3136, 1003520))
        self.assertEqual(ref.MTMD_DEFAULT_TOKENS, (8, 4096))


class QwenPreprocess(unittest.TestCase):

    def test_float_resize_constant_and_shape(self):
        img = np.full((9, 7, 3), 200, np.uint8)
        out = ref.resize_bicubic_float(img, 13, 5)
        self.assertEqual(out.shape, (5, 13, 3))
        self.assertTrue((out == 200).all())

    def test_float_coefficients_normalised(self):
        for n_in, n_out in ((5, 13), (50, 17), (4, 1)):
            _, _, w = ref.float_coefficients(n_in, n_out)
            np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-6)

    @unittest.skipIf(Image is None, "Pillow not installed")
    def test_float_resize_is_within_one_level_of_pillow(self):
        # the torch path rounds once; Pillow rounds and clips after each pass with fixed-point weights. On smooth
        # content they are at most 1 apart. On noise Pillow's clip between passes cuts bicubic overshoot that the
        # float path keeps until the end, so single values can differ by more (11 seen on random 23 x 31).
        yy, xx = np.mgrid[0:23, 0:31]
        img = np.stack([128 + 100 * np.sin(xx / 5.0 + yy / 7.0)] * 3, -1).astype(np.uint8)
        for w, h in ((47, 61), (13, 9), (64, 23)):
            ours = ref.resize_bicubic_float(img, w, h).astype(int)
            pil = np.asarray(Image.fromarray(img).resize((w, h), Image.BICUBIC)).astype(int)
            d = np.abs(ours - pil)
            self.assertLessEqual(int(d.max()), 1, f"{w}x{h}")
            self.assertGreater(float((d == 0).mean()), 0.7, f"{w}x{h}")

    def test_normalize_qwen(self):
        img = np.array([[[0, 255, 51]]], np.uint8)
        x = ref.normalize_qwen(img, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.assertEqual(x.shape, (3, 1, 1))
        self.assertEqual(float(x[0, 0, 0]), -1.0)
        self.assertEqual(float(x[1, 0, 0]), 1.0)
        self.assertAlmostEqual(float(x[2, 0, 0]), (51 - 127.5) / 127.5, places=6)

    @unittest.skipIf(Image is None, "Pillow not installed")
    def test_alpha_composite_matches_pillow_exhaustively(self):
        v, a = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
        rgba = np.stack([v, 255 - v, (v * 7) % 256, a], axis=-1).astype(np.uint8)       # 256 x 256 pairs
        ours = ref.alpha_composite_white(rgba)
        bg = Image.new("RGBA", (256, 256), (255, 255, 255, 255))
        theirs = np.asarray(Image.alpha_composite(bg, Image.fromarray(rgba)).convert("RGB"))
        self.assertTrue(np.array_equal(ours, theirs))

    def test_qwen_mode_does_not_pad(self):
        # a wide strip: mtmd pads with black, the original stretches to the exact grid
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.gguf"
            tiny_model(p, rng)
            img = np.full((9, 40, 3), 255, np.uint8)
            q = ref.VisionReference.load(str(p), ref.Mode.make("qwen")).preprocess(img, 6 * 64, 6 * 64)
            m = ref.VisionReference.load(str(p), ref.Mode.make("mtmd")).preprocess(img, 6 * 64, 6 * 64)
            self.assertTrue((q.resized == 255).all())
            self.assertTrue((m.resized == 0).any())


class QwenMaths(unittest.TestCase):

    def test_gelu_variants(self):
        x = np.linspace(-6, 6, 241).astype(np.float32)
        exact = np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in x.astype(float)])
        np.testing.assert_allclose(ref.gelu_erf(x), exact, atol=1e-6)
        d = np.abs(ref.gelu_tanh(x) - exact)
        self.assertGreater(float(d.max()), 1e-4)                     # a real difference, not a rounding one
        self.assertLess(float(d.max()), 1e-2)

    def test_mode_choices(self):
        q, m = ref.Mode.make("qwen"), ref.Mode.make("mtmd")
        self.assertEqual((q.vit_gelu, q.merger_gelu, q.eps), ("tanh", "erf", 1e-6))
        self.assertEqual((m.vit_gelu, m.merger_gelu, m.eps), ("tanh", "tanh", None))
        with self.assertRaises(ValueError):
            ref.Mode.make("other")

    def test_rope_qwen_matches_mtmd_layout(self):
        ys, xs = np.arange(0, 64, 3), np.arange(0, 64, 3)[::-1].copy()
        a = ref.rope_angles(ys, xs, 72)
        b = ref.rope_angles_qwen(ys, xs, 72)
        self.assertEqual(a.shape, b.shape)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    def test_positions_qwen_match_mtmd(self):
        rng = np.random.default_rng(9)
        side = 6
        t = rng.standard_normal((side * side, 5)).astype(np.float32)
        for npx, npy in ((8, 4), (6, 6), (2, 10), (14, 12)):
            order = ref.merge_window_order(npx, npy)
            a = ref.interpolate_positions(t, side, npx, npy)[order]
            b = ref.interpolate_positions_qwen(t, side, npx, npy, order)
            np.testing.assert_allclose(a, b, atol=1e-5)

    def test_merger_gelu_follows_mode(self):
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.gguf"
            tiny_model(p, rng)
            img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
            q = ref.VisionReference.load(str(p), ref.Mode.make("qwen"))
            x = rng.standard_normal((16, 16)).astype(np.float32)
            st: dict = {}
            q.merger(x, st)
            pre = ref.layer_norm(x, q.w.post_w, q.w.post_b, 1e-6).reshape(4, 64) @ q.w.mm0_w.T + q.w.mm0_b
            np.testing.assert_allclose(st["merger_hidden"], ref.gelu_erf(pre.astype(np.float32)), atol=1e-6)
            m = ref.VisionReference.load(str(p), ref.Mode.make("mtmd"))
            st2: dict = {}
            m.merger(x, st2)
            np.testing.assert_allclose(st2["merger_hidden"], ref.gelu_tanh(pre.astype(np.float32)), atol=1e-6)
            # both modes run end to end
            for model in (q, m):
                out, nx, ny = model.encode(img, 4, 4)
                self.assertEqual(out.shape, (nx * ny, 8))
                self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
