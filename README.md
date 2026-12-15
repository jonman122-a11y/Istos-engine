<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/istos-dark.svg">
    <img src="docs/istos-light.svg" width="380" alt="Istos Engine">
  </picture>
</h1>

<p align="center">
  Run Qwen mixture-of-experts models on a single NVIDIA GPU with C++ and CUDA.
</p>

<p align="center">
  <a href="#build-on-windows">Build</a> ·
  <a href="docs/MODEL_AREAS.md#serve-a-prepared-qwen4-pack">Run Qwen4</a> ·
  <a href="tools/mtp/README.md">MTP</a> ·
  <a href="docs/BENCHMARKS.md#qwen4-decode-experiments">Benchmarks</a> ·
  <a href="docs/ENGINE_UPDATE.md">Updates</a>
</p>

<a name="qwen4-decoding-with-speculative-verification"></a>

## Qwen4-35B-A3B · RTX 3090

Istos generated **229.0 tokens/s** with IQ3_XXS weights and native multi-token prediction (MTP). The grouped router lifted throughput from 223.6 tokens/s. It was faster in **all eight paired runs**, with identical output tokens.

| Workload | Tokens/s | Test |
| --- | ---: | --- |
| [Decode](docs/BENCHMARKS.md#qwen4-decode-experiments) | **229.0** | Two greedy and two sampled requests per run, 256-token cap |
| [Python](docs/BENCHMARKS.md#qwen4-code-and-prose) | **243.8** | One quicksort prompt, fixed seed, 800-token cap |
| [Prose](docs/BENCHMARKS.md#qwen4-serving-checks) | **206.7–211.6** | Two essay requests through the server, thinking off |
| [Prefill](docs/BENCHMARKS.md#qwen4-serving-checks) | **3,302** | One 64,862-token prompt, correct recall of a planted fact |

Measured in separate development runs on **one 24 GB RTX 3090**, a Ryzen 7 9800X3D and Windows 11. Prefill measures input speed. The other rows measure generation. [Test settings and limitations](docs/BENCHMARKS.md#qwen4-decode-experiments)

## Supported models

Qwen4 selects eight of 256 experts per layer for each token. Istos keeps frequently used experts in VRAM, holds others in a configurable host RAM budget and loads the rest from SSD. The scheduler can run an expert as soon as its weights arrive while other transfers continue.

With `--spec 3`, the MTP draft layer proposes up to two additional tokens. Qwen4 checks them together with the current token. Both builds in the router comparison accepted 62.82% of proposals.

| Model | What Istos supports |
| --- | --- |
| **Qwen4-35B-A3B** | Batched prompt processing, prepared IQ3_XXS and UD-Q4_K_M packs, [native MTP](tools/mtp/README.md), optional [DFlash2 verification](docs/MODEL_AREAS.md#qwen4-draft-and-decode-settings) and [GPU-resident Trellis experts](docs/BENCHMARKS.md#qwen4-decode-experiments) |
| **Qwen3.8-Flash-Next** | IQ3_S and experimental Trellis packs, speculative decoding, conversation checkpoints, [image embeddings](tools/vision/README.md) and [residual adapters](tools/training/qe_fit) |

Istos also includes [DeepSeek CPU inspection and routing tools](docs/MODEL_AREAS.md#deepseek-cpu-tools) and experimental [Chatterbox Nano speech code](src/nano).

## Build on Windows

**For inference**, bring a compatible model, prepared expert pack, tokenizer and expert profile. The source release omits model weights, pack exporters and evaluation inputs. A stock GGUF alone is insufficient. [Check the Qwen4 input requirements](docs/MODEL_AREAS.md#serve-a-prepared-qwen4-pack) before building.

Open an x64 Developer PowerShell for Visual Studio 2022 with C++ build tools, Git, CMake 3.26 or newer and Ninja. For the RTX 3090 build below, install CUDA Toolkit 13.0 with `nvcc` on `PATH`. Keep both repositories in the same parent directory.

```powershell
git clone https://github.com/jonman122-a11y/Istos-engine.git
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp switch --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d
Set-Location Istos-engine
$ggmlSource = (Resolve-Path ../llama.cpp).Path
```

### Qwen4

```powershell
cmake -S . -B build-qwen4 -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=QWEN4_35B
cmake --build build-qwen4 --parallel 2
```

Run `build-qwen4/istos-qwen4.exe` with the [prepared pack example](docs/MODEL_AREAS.md#serve-a-prepared-qwen4-pack). The example uses UD-Q4_K_M. For the IQ3_XXS path, supply the matching assets and [draft runtime](tools/mtp/README.md), then follow the [MTP and split-head settings](docs/MODEL_AREAS.md#qwen4-draft-and-decode-settings).

The native executable speaks the Strata protocol over standard input and output. Use the [Strata front end](https://github.com/Niko1221/Strata) for HTTP.

### Flash-Next

Each model uses a separate executable. To build `build-flash/istos.exe`, run these commands in the same shell.

```powershell
cmake -S . -B build-flash -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=FLASH_NEXT
cmake --build build-flash --parallel 2
```

### CPU tests

The [unit tests](tests/unit) use synthetic inputs and run without a GPU or model weights. Install Python 3.11 or later before configuring to include the CLI and process tests. Add `-DQE_VISION=ON` to include vision preprocessing.

```powershell
cmake -S . -B build-cpu -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=OFF -DQE_TESTS=ON
cmake --build build-cpu --parallel 2
ctest --test-dir build-cpu --output-on-failure
```

## Earlier comparisons

- **Qwen4 and llama.cpp.** With the same UD-Q4_K_M weights, Istos generated 76.3 tok/s with all experts in VRAM and llama.cpp generated 73.0 tok/s with ten expert layers on CPU. A later Istos build processed **3,639–3,677 input tok/s** on shuffled 4,096-token prompts with no prefix reuse. Only Istos ran that later test. [Placement and prompt benchmarks](docs/BENCHMARKS.md#qwen4-prompt-processing-and-generation)
- **Flash-Next and Strata.** With IQ3_S weights, Istos finished 24 reasoning questions in **123.5 s** on average against Strata’s 148.7 s. Both scored 24/24 on both passes. [Time to answer and numerical agreement](docs/BENCHMARKS.md#flash-next-correctness-and-time-to-answer)
- **Flash-Next memory and latency.** Mixed-bit Pack A reduced peak host RAM from 33.9 to 21.9 GiB on a [329-question test](docs/BENCHMARKS.md#speed-and-host-memory-on-larger-question-sets) and took longer to finish. In a separate [conversation test](docs/BENCHMARKS.md#multi-turn-latency), IQ3_S delivered the first token in 0.42–0.98 s on 20 warm follow-ups.

## Credits and license

- **Niko1221 and the Strata contributors** developed the original engine and serving stack. Istos uses selected Strata CPU and CUDA kernels, GGUF loading code, memory and file-I/O helpers, and speculative-drafting routines. Strata also provided the Flash-Next numerical reference. Istos implements layer execution, expert placement and scheduling, adaptive caching and trellis execution. [Strata](https://github.com/Niko1221/Strata) · [Vendored sources and provenance](vendor/strata/VENDORED.md)
- **llama.cpp and ggml contributors** provide the tensor library, quantized CPU operations and CUDA matrix-multiplication code used in the build. llama.cpp also served as the independent Qwen4 reference. [Pinned upstream revision](https://github.com/ggml-org/llama.cpp/commit/3cf03257f219afbe7334045ff7c6a06ac68c627d)
- **The Qwen team** created both model families. The tested Flash-Next checkpoint was assembled by SC117 from ISTA-DASLab’s GSQ/RCO work and orcarouter’s abliterated tensors. The Qwen4 tests used prepared SC117 IQ3_XXS weights and, for the earlier comparison, SC117’s abliterated version of Unsloth’s UD-Q4_K_M. [Flash-Next checkpoint and credits](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) · [Qwen4 UD checkpoint and credits](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- **The QTIP and YAQA authors** contributed trellis quantization and adaptive-rounding methods used in developing the experimental packs. [QTIP](https://arxiv.org/abs/2406.11235) · [YAQA](https://arxiv.org/abs/2505.22988)
- **Qwen, DeepSeek and the Delta contributors** provide reference model architectures and routing formulas. The [model guide](docs/MODEL_AREAS.md) and [MTP tools](tools/mtp/README.md) describe the relevant checkpoints and conversion steps.
- **Sean Barrett and the stb contributors** provide the [image decoder and license](tools/vision/third_party/stb_image.h). The [vision guide](tools/vision/README.md) credits the preprocessing and encoder references.
- **Resemble AI** developed the Chatterbox Nano speech model used by the experimental native speech path. [Chatterbox Nano](https://huggingface.co/ResembleAI/chatterbox-nano)

Istos Engine uses the MIT license. The bundled Strata and ggml sources retain their own notices. Model weights are distributed under their respective licenses. [Istos license](LICENSE) · [Strata license](vendor/strata/LICENSE) · [ggml license](vendor/strata/third_party/ggml/LICENSE)
