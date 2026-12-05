# Istos Engine

Istos runs large Qwen mixture-of-experts models on a single NVIDIA GPU. Each layer chooses a few experts for the current token. Istos keeps frequently used experts in VRAM, holds others within a configurable host RAM budget and reads the rest from SSD on demand. Its scheduler can run an expert whose weights have arrived while other transfers are still in flight.

The project began with Qwen3.8-Flash-Next on a 24 GB RTX 3090. *Istos* is Greek for a loom.

## Supported models

| Model | Tested capabilities |
| --- | --- |
| Qwen3.8-Flash-Next | Text generation with native IQ3_S, uniform trellis and Pack A, an experimental pack with bit widths assigned per expert. Supports speculative decoding, conversation checkpoints, image embeddings and residual adapters. |
| Qwen4-35B-A3B | Text generation and batched prompt processing with a prepared UD-Q4_K_M checkpoint. Uses a separately compiled executable sized for Qwen4. |

Istos is a native backend. Strata’s Python server supplies the HTTP API and communicates with the executable over standard input and output. This repository also includes the Flash-Next residual-adapter trainer and an experimental Chatterbox Nano speech implementation. [Model setup and serving](docs/MODEL_AREAS.md) · [Native trainer](tools/training/qe_fit) · [Nano source](src/nano)

## What we tested

- **Flash-Next agreement.** With fixed expert placement, all 12,644 target-token log probabilities across 36 sequences matched Strata to the nine decimal places reported. Separate serving checks covered generation, tool calls, adapters and image input.
- **Flash-Next reasoning.** On two passes over 24 questions, Istos IQ3_S finished in 118.7 and 128.3 seconds, Istos Pack A in 130.8 and 131.6 seconds, and Strata IQ3_S in 146.0 and 151.3 seconds. All three scored 24/24 on each pass. Under a 6,144-token cap on seven harder questions, Istos IQ3_S submitted one correct final answer and Pack A submitted zero.
- **Qwen4 throughput.** On a 4,096-token input, Istos processed 997.3 prompt tokens/s with 8,000 expert slots and generated 73.0 tokens/s on a separate decode workload. With slots for all 10,240 experts the results were 908.4 and 76.3 tokens/s. A llama.cpp configuration on the same checkpoint and machine reached 1,283.1 and 73.0 tokens/s.

These are measurements from Windows development builds on one Ryzen 7 9800X3D and RTX 3090. The benchmark record gives the workload, placement, scoring method and limits on reproducing the results. [Benchmark record](docs/BENCHMARKS.md)

## Build on Windows

Start an x64 Developer PowerShell for Visual Studio 2022 with C++ build tools, Git, CMake 3.26 or newer, and Ninja. Clone the two repositories as siblings and check out the pinned llama.cpp revision. The following commands build and run the CPU tests.

```powershell
git clone https://github.com/jonman122-a11y/Istos-engine.git
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp switch --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d
Set-Location Istos-engine
$ggmlSource = (Resolve-Path ../llama.cpp).Path
cmake -S . -B build-cpu -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=OFF -DQE_TESTS=ON
cmake --build build-cpu --parallel 2
ctest --test-dir build-cpu --output-on-failure
```

The CPU tests exercise the engine with synthetic inputs. Serving uses CUDA. The tested RTX 3090 configuration uses CUDA Toolkit 13.0 with `nvcc` on `PATH` and compute capability 8.6. In the same shell, build the Flash-Next backend with the following commands.

```powershell
cmake -S . -B build-flash -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=FLASH_NEXT
cmake --build build-flash --parallel 2
```

This produces `build-flash/istos.exe`. To serve a model, supply compatible weights, a prepared expert pack and an expert profile. The public source snapshot ships separately from the weights, pack exporters and evaluation fixtures. The model guide includes the Qwen4 build and a serving example. [Model guide](docs/MODEL_AREAS.md) · [Unit tests](tests/unit)

## Credits and license

- **Niko1221 and the Strata contributors** developed the original engine and serving stack. Istos uses selected Strata CPU and CUDA kernels, GGUF loading code, memory and file-I/O helpers, and speculative-drafting routines. Strata also provided the Flash-Next numerical reference. Istos implements layer execution, expert placement and scheduling, adaptive caching and trellis execution. [Strata](https://github.com/Niko1221/Strata) · [Vendored sources and provenance](vendor/strata/VENDORED.md)
- **llama.cpp and ggml contributors** provide the tensor library, quantized CPU operations and CUDA matrix-multiplication code used in the build. llama.cpp also served as the independent Qwen4 reference. [Pinned upstream revision](https://github.com/ggml-org/llama.cpp/commit/3cf03257f219afbe7334045ff7c6a06ac68c627d)
- **The Qwen team** created both model families. The tested Flash-Next checkpoint was assembled by SC117 from ISTA-DASLab’s GSQ/RCO work and orcarouter’s abliterated tensors. The Qwen4 tests used SC117’s abliterated version of Unsloth’s UD-Q4_K_M. [Flash-Next checkpoint and credits](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) · [Qwen4 checkpoint and credits](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- **The QTIP and YAQA authors** contributed trellis quantization and adaptive-rounding methods used in developing the experimental packs. [QTIP](https://arxiv.org/abs/2406.11235) · [YAQA](https://arxiv.org/abs/2505.22988)
- **Resemble AI** developed the Chatterbox Nano speech model used by the experimental native speech path. [Chatterbox Nano](https://huggingface.co/ResembleAI/chatterbox-nano)

Istos Engine uses the MIT license. The bundled Strata and ggml sources retain their own notices. Model weights are distributed under their respective licenses. [Istos license](LICENSE) · [Strata license](vendor/strata/LICENSE) · [ggml license](vendor/strata/third_party/ggml/LICENSE)
