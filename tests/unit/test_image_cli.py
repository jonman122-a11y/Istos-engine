"""CPU-only end-to-end checks. Usage: python test_image_cli.py path/to/istos-image[.exe]."""

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


def write_header(path, header, data_bytes=0):
    encoded = json.dumps(header, separators=(",", ":")).encode("ascii")
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        output.write(bytes(data_bytes))


def write_model(path, shapes):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, shape in shapes.items():
        end = offset + 2 * math.prod(shape)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": (offset, end)}
        offset = end
    write_header(path, header, offset)


def zimage_shapes():
    # One tiny block in each of the main, noise and context groups.
    dim, head, ff, patch, caption, hidden, modulation = 16, 4, 24, 16, 8, 8, 8
    shapes = {
        "x_embedder.weight": (dim, patch),
        "x_embedder.bias": (dim,),
        "x_pad_token": (1, dim),
        "cap_pad_token": (1, dim),
        "cap_embedder.0.weight": (caption,),
        "cap_embedder.1.weight": (dim, caption),
        "cap_embedder.1.bias": (dim,),
        "t_embedder.mlp.0.weight": (hidden, 8),
        "t_embedder.mlp.0.bias": (hidden,),
        "t_embedder.mlp.2.weight": (modulation, hidden),
        "t_embedder.mlp.2.bias": (modulation,),
        "final_layer.adaLN_modulation.1.weight": (dim, modulation),
        "final_layer.adaLN_modulation.1.bias": (dim,),
        "final_layer.linear.weight": (patch, dim),
        "final_layer.linear.bias": (patch,),
    }
    block = {
        "attention.qkv.weight": (3 * dim, dim),
        "attention.out.weight": (dim, dim),
        "attention.q_norm.weight": (head,),
        "attention.k_norm.weight": (head,),
        "attention_norm1.weight": (dim,),
        "attention_norm2.weight": (dim,),
        "ffn_norm1.weight": (dim,),
        "ffn_norm2.weight": (dim,),
        "feed_forward.w1.weight": (ff, dim),
        "feed_forward.w3.weight": (ff, dim),
        "feed_forward.w2.weight": (dim, ff),
    }
    for group in ("layers", "noise_refiner", "context_refiner"):
        prefix = f"{group}.0."
        shapes.update({prefix + name: shape for name, shape in block.items()})
        if group != "context_refiner":
            shapes[prefix + "adaLN_modulation.0.weight"] = (4 * dim, modulation)
            shapes[prefix + "adaLN_modulation.0.bias"] = (4 * dim,)
    return shapes


class ImageCliTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="istos-image-cli-")))
        self.model = self.directory / "fixture model.safetensors"
        write_model(self.model, zimage_shapes())
        self.flux = self.directory / "flux.safetensors"
        write_model(self.flux, {"double_blocks.0.img_attn.qkv.weight": (1,), "single_blocks.0.linear1.weight": (1,)})

    def invoke(self, *args, status=0):
        result = subprocess.run(
            [str(self.executable), *args],
            cwd=self.directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, status, f"{args}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")
        return result

    def test_default_and_custom_dimensions(self):
        default = self.invoke("inspect", self.model.name)
        self.assertIn("family: Z-Image (NextDiT)", default.stdout)
        self.assertIn("ESTIMATED at 1024x1024: 4096 image tokens", default.stdout)
        custom = self.invoke("inspect", "--height", "768", self.model.name, "--width", "128")
        self.assertIn("ESTIMATED at 128x768: 384 image tokens", custom.stdout)
        limits = self.invoke("inspect", "--width", "8192", "--height", "16", self.model.name)
        self.assertIn("ESTIMATED at 8192x16: 512 image tokens", limits.stdout)

    def test_checkpoint_prefix_and_other_family(self):
        model = self.directory / "checkpoint.safetensors"
        shapes = {"model.diffusion_model." + name: shape for name, shape in zimage_shapes().items()}
        shapes["vae.decoder.conv_in.weight"] = (1,)
        write_model(model, shapes)
        result = self.invoke("inspect", model.name, self.flux.name)
        self.assertIn("family: Z-Image (NextDiT) (checkpoint)", result.stdout)
        self.assertIn("family: FLUX.1", result.stdout)
        self.assertEqual(result.stdout.count("ESTIMATED at"), 1)
        self.assertEqual(result.stderr, "")

    def test_missing_and_wrong_shape_do_not_estimate(self):
        model = self.directory / "invalid.safetensors"
        key = "layers.0.feed_forward.w3.weight"
        for changed_shape, problem in ((None, "missing "), ((1,), "shape of ")):
            with self.subTest(changed_shape=changed_shape):
                shapes = zimage_shapes()
                if changed_shape is None:
                    del shapes[key]
                else:
                    shapes[key] = changed_shape
                write_model(model, shapes)
                result = self.invoke("inspect", model.name, status=1)
                self.assertIn("family: Z-Image (NextDiT)", result.stdout)
                self.assertIn("invalid Z-Image configuration", result.stderr)
                self.assertIn(problem + key, result.stderr)
                self.assertNotIn("ESTIMATED", result.stdout)

    def test_zero_and_out_of_range_model_dimensions(self):
        model = self.directory / "invalid.safetensors"
        cases = (
            ("t_embedder.mlp.0.weight", (8, 0)),
            ("layers.0.attention.q_norm.weight", ((1 << 32) + 4, 0)),
        )
        for name, shape in cases:
            with self.subTest(name=name):
                shapes = zimage_shapes()
                shapes[name] = shape
                write_model(model, shapes)
                result = self.invoke("inspect", model.name, status=1)
                self.assertIn("cannot read the configuration from the shapes", result.stderr)
                self.assertNotIn("ESTIMATED", result.stdout)

    def test_invalid_header_shapes_and_ranges(self):
        malformed = self.directory / "malformed.safetensors"
        cases = (
            ("BF16", (-1,), (0, 0), "bad shape"),
            ("BF16", (2,), (0, 4), "data runs past"),
            ("BF16", (2,), (0, 0), "bytes do not match"),
        )
        for dtype, shape, data_offsets, message in cases:
            with self.subTest(shape=shape, data_offsets=data_offsets):
                write_header(malformed, {"decoder.weight": {"dtype": dtype, "shape": shape, "data_offsets": data_offsets}})
                result = self.invoke("inspect", malformed.name, status=1)
                self.assertIn(message, result.stderr)
                self.assertNotIn("family:", result.stdout)

    def test_tensor_size_overflow_is_rejected(self):
        # Both headers claim zero bytes. The first overflows element count,
        # and the second has a representable count but overflows byte size.
        model = self.directory / "invalid.safetensors"
        for dtype, shape in (("BF16", (1 << 32, 1 << 32)), ("F32", (1 << 62,))):
            with self.subTest(dtype=dtype, shape=shape):
                write_header(model, {"decoder.weight": {"dtype": dtype, "shape": shape, "data_offsets": (0, 0)}})
                result = self.invoke("inspect", model.name, status=1)
                self.assertIn("tensor size overflows", result.stderr)
                self.assertNotIn("family:", result.stdout)

    def test_zero_elements_are_valid(self):
        model = self.directory / "empty tensor.safetensors"
        shape = (1 << 32, 1 << 32, 0)
        write_header(model, {"decoder.weight": {"dtype": "U8", "shape": shape, "data_offsets": (0, 0)}})
        self.assertIn("family: VAE", self.invoke("inspect", model.name).stdout)

    def test_missing_malformed_and_unknown_files_fail_but_continue(self):
        malformed = self.directory / "short.safetensors"
        malformed.write_bytes(b"short")
        unknown = self.directory / "unknown.safetensors"
        write_model(unknown, {"unrecognized.weight": (1,)})
        result = self.invoke("inspect", "missing.safetensors", malformed.name, unknown.name, self.flux.name, status=1)
        self.assertIn("missing.safetensors", result.stderr)
        self.assertIn("shorter than 8 bytes", result.stderr)
        self.assertIn("unknown image model family", result.stderr)
        self.assertIn("family: FLUX.1", result.stdout)

    def test_usage_help_and_dash_filename(self):
        for args in ((), ("generate",), ("inspect",), ("inspect", "--")):
            with self.subTest(args=args):
                self.assertIn("Usage:", self.invoke(*args, status=2).stderr)
        for args in (("--help",), ("inspect", "-h")):
            with self.subTest(args=args):
                self.assertIn("Usage:", self.invoke(*args).stdout)
        dash = self.directory / "-fixture.safetensors"
        self.flux.rename(dash)
        self.assertIn("family: FLUX.1", self.invoke("inspect", "--", dash.name).stdout)

    def test_invalid_options_are_rejected_before_opening_files(self):
        for flag in ("--width", "--height"):
            for value in ("", "-16", "0", "15", "1025", "8208", "64junk", "32.0", " 64", "21474836480"):
                with self.subTest(flag=flag, value=value):
                    result = self.invoke("inspect", self.model.name, flag, value, status=2)
                    self.assertIn(f"{flag} requires a multiple of 16", result.stderr)
                    self.assertEqual(result.stdout, "")
            self.assertIn(f"{flag} requires", self.invoke("inspect", self.model.name, flag, status=2).stderr)
            repeated = self.invoke("inspect", self.model.name, flag, "64", flag, "32", status=2)
            self.assertIn("repeated option", repeated.stderr)
        self.assertIn("unknown option", self.invoke("inspect", "--widht", "64", self.model.name, status=2).stderr)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ImageCliTests.executable = Path(sys.argv[1]).resolve(strict=True)
    unittest.main(argv=[sys.argv[0], *sys.argv[2:]])
