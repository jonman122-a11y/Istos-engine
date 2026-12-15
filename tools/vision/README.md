# Istos vision encoder

Istos Vision encodes still images for compatible Qwen3.8 Flash-Next models. The native executable uses CUDA and cuBLAS to write SVE1 embedding files. The default `qwen` mode follows the Qwen3-VL model and Transformers image processor. The `mtmd` mode follows llama.cpp for comparison.

## Build and test

Run from the repository root in an x64 Developer Command Prompt with MSVC 2022, CMake 3.26 or newer, and Ninja. To configure this directory independently, replace `tools/vision` with its path.

The CPU tests use synthetic images and require only the C++ toolchain.

```cmd
cmake -S tools/vision -B build-vision-cpu -G Ninja -DQE_CUDA=OFF
cmake --build build-vision-cpu --target istos-vision-tests
ctest --test-dir build-vision-cpu --output-on-failure
```

Build the encoder in the same development shell with a compatible CUDA Toolkit on `PATH`. Architecture 86 targets the RTX 3090. Set `CMAKE_CUDA_ARCHITECTURES` to suit your GPU.

```cmd
cmake -S tools/vision -B build-vision -G Ninja -DQE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-vision --target istos-vision
```

Install NumPy and Pillow in your Python environment for the independent reference tests. They generate their fixtures locally and run without a GPU.

```cmd
python -m pip install numpy pillow
python -m unittest discover -s tools/vision/tests -p test_reference_small.py -v
```

## Encode an image

Supply a compatible GGUF vision projector with a `qwen3vl_merger` projector. Weights are distributed separately under their own terms.

```cmd
build-vision\istos-vision.exe --mmproj path\to\mmproj.gguf --gpu --mode qwen
```

Wait for `READY <embedding_width>`, then enter `ENC input.png output.sve1`. Use an output path without spaces. The process replies with `OK <tokens> <grid_width> <grid_height> <ms>` or `ERR <message>`. Enter `QUIT` to exit. SVE1 contains a five-field little-endian header followed by row-major float32 embeddings.

Use `--min-tokens` and `--max-tokens` or `--min-pixels` and `--max-pixels` to set the image budget. The target Qwen3.8 Flash-Next projector uses a 32 × 32 pixel grid per image token. The `--resize pil` and `--vit-gelu erf` switches select alternate preprocessing and ViT activation settings in `qwen` mode.

## Upstream references

- The Transformers Qwen3-VL model and Qwen2-VL processors define the default vision math and image transforms. [Qwen3-VL](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_vl) · [Qwen2-VL](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen2_vl)
- The compatibility mode follows llama.cpp's image grid and vision arithmetic. [llama.cpp mtmd](https://github.com/ggml-org/llama.cpp/tree/master/tools/mtmd)
- Strata's `strata-vision` established the compatible command line, resident protocol and SVE1 format.
- Sean Barrett and contributors' `stb_image.h` decodes images. The vendored header retains the original copyright and MIT license. [stb](https://github.com/nothings/stb)
