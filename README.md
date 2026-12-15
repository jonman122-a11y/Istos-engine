# Istos Engine

Istos runs large Qwen mixture-of-experts models on a single NVIDIA GPU. Each layer chooses a few experts for the current token. Istos keeps frequently used experts in VRAM, holds others within a configurable host RAM budget and reads the rest from SSD on demand. Its scheduler can run an expert whose weights have arrived while other transfers are still in flight.

The project began with Qwen3.8-Flash-Next on a 24 GB RTX 3090.

[What changed](docs/ENGINE_UPDATE.md) · [Qwen4 draft setup](tools/mtp/README.md) · [Image encoder](tools/vision/README.md) · [Paired performance tests](docs/BENCHMARKS.md#qwen4-decode-experiments)

## Supported models

| Model | Tested capabilities |
| --- | --- |
| Qwen3.8-Flash-Next | Text generation with native IQ3_S, uniform trellis and Pack A, an experimental pack with bit widths assigned per expert. Supports speculative decoding, conversation checkpoints, image embeddings and residual adapters. |
| Qwen4-35B-A3B | Text generation and batched prompts with prepared UD-Q4_K_M and IQ3_XXS packs, native multi-token prediction, and selected Trellis expert layouts. Uses a separately compiled executable sized for Qwen4. |

Istos is a native backend. Strata’s Python server supplies the HTTP API and communicates with the executable over standard input and output. This repository also includes the Flash-Next residual-adapter trainer and an experimental Chatterbox Nano speech implementation. [Model setup and serving](docs/MODEL_AREAS.md) · [Native trainer](tools/training/qe_fit) · [Nano source](src/nano)

## Benchmarks on one RTX 3090

Measured on Windows 11 with a Ryzen 7 9800X3D and one 24 GB RTX 3090. Prompt processing measures how fast the engine reads input. Generation measures how fast it writes new tokens. Time to finish a question also depends on how many tokens the model writes.

### Flash-Next on Istos and Strata

Each configuration answered the same 24 reasoning questions twice, reversing engine order on the second pass. All three scored **24/24 on both passes**. The time column is the mean of the two panel totals. Host RAM is the peak working set of the serving processes in each pass.

| Engine and expert weights | Time for 24 answers ↓ | Generation after first token ↑ | Peak host RAM |
| --- | ---: | ---: | ---: |
| Istos · native IQ3_S | **123.5 s** | **56.2 tok/s** | 28.54–29.29 GiB |
| Istos · mixed-bit Pack A | 131.2 s | 50.1 tok/s | **21.55 GiB** |
| Strata · native IQ3_S | 148.7 s | 50.1 tok/s | 28.10–28.46 GiB |

With the same IQ3_S weights, Istos finished the panel **16.9% sooner** than Strata. Pack A finished **11.7% sooner** than Strata at the same pooled generation rate. Its first tokens arrived earlier, and it wrote 767 fewer tokens per pass on average. Both Istos configurations used four-token speculative drafting. Strata also used its suffix drafter.

- **Broader workloads.** On 329 reasoning, Python and planning questions with tokens reserved for the final answer, Istos IQ3_S and adaptive Pack A both scored 329/329. IQ3_S finished in 1,877.6 s using 33.9 GiB peak host RAM. Pack A took 2,184.5 s using 21.9 GiB. On seven harder questions under a 6,144-token cap, IQ3_S submitted one correct answer and Pack A submitted zero.
- **Conversation reuse.** On a 21-request synthetic conversation test with a roughly 12,000-token shared prompt, checkpoint-enabled Istos reused 11,849–12,099 tokens on the 20 follow-ups. Time to first token on those requests was **0.42–0.98 s**.
- **Numerical agreement.** With fixed expert placement, Istos matched Strata on all 12,644 target-token log probabilities across 36 sequences, to the nine decimal places reported.

### Qwen4-35B-A3B on Istos and llama.cpp

The December 5 snapshot benchmarks used the same UD-Q4_K_M checkpoint and token IDs. Prompt speed used a 4,096-token input. Generation speed is the median across eight separate prompts generating 256 tokens each.

| Engine and expert placement | Prompt processing ↑ | Generation ↑ |
| --- | ---: | ---: |
| Istos · 8,000 expert slots | 997.3 tok/s | 73.0 tok/s |
| Istos · all 10,240 experts in VRAM | 908.4 tok/s | **76.3 tok/s** |
| llama.cpp · experts in the first 10 layers on CPU | **1,283.1 tok/s** | 73.0 tok/s |

**Later development build.** With the model’s n-gram table in a separate file, Istos processed a freshly shuffled 4,096-token input at **3,639–3,677 prompt tok/s** across two rounds, with zero prefix tokens reused. Generation was **73.1–73.5 tok/s**. Those rounds used an Istos build newer than the December 5 snapshot and covered Istos only. [Benchmark methods, individual runs and limits](docs/BENCHMARKS.md)

### Qwen4 decoding with speculative verification

In a separate matched test with prepared IQ3_XXS weights and the split head enabled, the grouped router raised pooled decode throughput from **223.6 to 229.0 tok/s** across eight paired runs. All generated IDs matched. With three-bit Trellis experts on the GPU, device-side planning and a two-word decoder each improved throughput in separate comparisons. Native IQ experts were still faster. See the [measurement conditions and limitations](docs/BENCHMARKS.md#qwen4-decode-experiments) for the differences in weights, generation length and settings.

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

The CPU tests exercise the engine with synthetic inputs. Install Python 3.11 or later before configuring to include the CLI and process tests. Add `-DQE_VISION=ON` to include the vision preprocessing test in a CPU build. Serving uses CUDA. The tested RTX 3090 configuration uses CUDA Toolkit 13.0 with `nvcc` on `PATH` and compute capability 8.6. In the same shell, build the Flash-Next backend with the following commands.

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
- **Qwen, DeepSeek and the Delta contributors** provide reference model architectures and routing formulas. The [model guide](docs/MODEL_AREAS.md) and [MTP tools](tools/mtp/README.md) describe the relevant checkpoints and conversion steps.
- **Sean Barrett and the stb contributors** provide the [image decoder and license](tools/vision/third_party/stb_image.h). The [vision guide](tools/vision/README.md) credits the preprocessing and encoder references.
- **Resemble AI** developed the Chatterbox Nano speech model used by the experimental native speech path. [Chatterbox Nano](https://huggingface.co/ResembleAI/chatterbox-nano)

Istos Engine uses the MIT license. The bundled Strata and ggml sources retain their own notices. Model weights are distributed under their respective licenses. [Istos license](LICENSE) · [Strata license](vendor/strata/LICENSE) · [ggml license](vendor/strata/third_party/ggml/LICENSE)
