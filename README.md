<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/istos-dark.svg">
    <img src="docs/istos-light.svg" width="380" alt="Istos Engine">
  </picture>
</h1>

<p align="center">
  Chat with local models on Windows using CUDA, Vulkan or an AVX2 CPU.
</p>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#supported-models">Models</a> ·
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
| [Prose](docs/BENCHMARKS.md#december-24-serving-check) | **274** | Two runs of one essay request through the server, thinking off |
| [Prefill](docs/BENCHMARKS.md#december-24-serving-check) | **4,929** | One 64,862-token prompt, correct recall of a planted fact |

Measured in separate development runs on **one 24 GB RTX 3090**, a Ryzen 7 9800X3D and Windows 11. Prefill measures input speed. The other rows measure generation. The first two rows are from an older build than the last two. [Test settings and limitations](docs/BENCHMARKS.md#qwen4-decode-experiments)

## Get started

**[Download Istos Desktop 3.7 for Windows x64](https://github.com/jonman122-a11y/Istos-engine/releases/download/v0.1.0-preview.3.7/Istos-Desktop-0.1.0-preview.3.7-windows-x64.zip)** · [Release notes and checksum](https://github.com/jonman122-a11y/Istos-engine/releases/tag/v0.1.0-preview.3.7)

Extract the entire ZIP into a new folder, open **Istos.exe** and run **System tests → Run quick checks**. This unsigned Windows x64 preview needs an AVX2 CPU and [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/). Istos opens in its own window. Test sharing starts off. From 3.7 on, Istos looks for newer versions on GitHub and offers **Restart to update**. You can turn that off.

**Already have a GGUF?** Open **Model finder → Browse**, choose a trusted single-file model and click **Add**. This saves a local shortcut. You can also search Hugging Face from Model finder. Review the publisher and license before downloading. Fit and speed ranges are estimates. Istos tries its own [general Vulkan engine](src/any/README.md) and the CPU on your PC and keeps the faster one that works.

**Starting with Qwen4?** Choose **IQ3_XXS** and leave **Automatic** selected. The model card shows the proposed engine and memory settings before the 25.2 GiB download. Allow about 27.2 GiB of disk space for CPU setup or 56.4 GiB for GPU preparation. The first reply checks whether the model runs. Memory estimates are advisory.

**Chat inside Istos.** Load the model and wait for the first reply check. Type in **Message Istos** and press Enter. Shift+Enter starts a new line. Closing the window leaves Istos running. To quit, right-click the notification area icon and choose **Exit Istos**.

**File access.** Tools start off. When you enable them on a built-in Qwen4 preset, file readers can use only the attachments selected for that message. A proposed file or revision is a preview you can download. Without a connected folder, Qwen has no file browser or shell. Choosing a model file does not give the model access to the surrounding folder.

**Working in a folder (optional).** With a built-in Qwen4 preset you can connect one folder. With Tools on, Qwen can then read, search and change its files. Turn off the writing switch if it should only read. Running commands is a separate switch that starts off. Commands are not confined to the folder. They run with your Windows account, so read each one before you approve it. Connect only folders you have a copy of.

**Memory.** Istos can remember facts from your chats in a file on this PC. It is on at first. Open **Memory** to read, delete or pause it.

| IQ3_XXS hardware | Automatic plan |
| --- | --- |
| NVIDIA SM 8.6, 8.9 or 12.0 | CUDA 13 with a cache and context sized for available memory. Blackwell is experimental. |
| [6 GiB GTX 1060](docs/BUILD.md#gtx-1060-with-6-gib) | Experimental CUDA 12 hybrid with a 4,096-token window. The CPU runs experts missing from the GPU cache. |
| 3 GiB GTX 1060, unsupported or unrecognized GPU | [AVX2 CPU](src/cpu/README.md), 1,024-token window and greedy text generation |

**UD-Q4_K_M** requires a supported modern GPU. Model weights and the MTP draft used in the speed benchmarks are separate from the ZIP. For a hardware plan without a model download, run `.\Istos.exe doctor --json | Out-String` in PowerShell.

**Local API** is optional. Load a built-in Qwen4 preset, enable the API in Chat and copy the temporary key into a local client. The base URL is `http://127.0.0.1:8080/v1`. Use Bearer authentication for `GET /models` and text-only `POST /chat/completions` with JSON or streaming replies. Disabling the API or unloading the model revokes the key.

[Developer guide](docs/BUILD.md) · [Qwen4 setup](docs/MODEL_AREAS.md#serve-a-prepared-qwen4-pack) · [MTP setup](tools/mtp/README.md) · [Report an issue](https://github.com/jonman122-a11y/Istos-engine/issues)

## Supported models

Qwen4 selects eight of 256 experts per layer for each token. Istos keeps frequently used experts in VRAM, holds others in a configurable host RAM budget and loads the rest from SSD. The scheduler can run an expert as soon as its weights arrive while other transfers continue.

With `--spec 3`, the MTP draft layer proposes up to two additional tokens. Qwen4 checks them together with the current token. Both builds in the router comparison accepted 62.82% of proposals.

| Model | What Istos supports |
| --- | --- |
| **Qwen4-35B-A3B** | Batched prompt processing, prepared IQ3_XXS and UD-Q4_K_M packs, [native MTP](tools/mtp/README.md), optional [DFlash2 verification](docs/MODEL_AREAS.md#qwen4-draft-and-decode-settings) and [GPU-resident Trellis experts](docs/BENCHMARKS.md#qwen4-decode-experiments) |
| **Other GGUF models** | [General Vulkan engine](src/any/README.md) for Llama, Mistral, Qwen2 to Qwen3.5, Qwen4, Gemma 3, Command R, InternLM2, GLM-4.7-Flash and Nemotron-H files on NVIDIA, AMD or Intel graphics. Finder chat uses an 8,192-token window. Intel is untested. |
| **Qwen3-8B Q6_K** | [Direct Vulkan](src/vulkan_direct/README.md) on compatible devices, with [a Python adapter](tools/vulkan_direct/README.md) and Desktop text chat |
| **GGUF on the CPU** | [CPU text chat](src/gguf/README.md) for compatible ChatML, Llama 3 and Gemma templates on AVX2/BMI2 CPUs. Finder chat uses a 2,048-token window. Tools and Local API require a built-in Qwen4 preset. |
| **Qwen3.8-Flash-Next** | IQ3_S and experimental Trellis packs, speculative decoding, conversation checkpoints, [image embeddings](tools/vision/README.md) and [residual adapters](tools/training/qe_fit) |

Istos also includes [DeepSeek CPU inspection and routing tools](docs/MODEL_AREAS.md#deepseek-cpu-tools) and experimental [Chatterbox Nano speech code](src/nano).

## Earlier comparisons

- **Qwen4 and llama.cpp.** With the same UD-Q4_K_M weights, Istos generated 76.3 tok/s with all experts in VRAM and llama.cpp generated 73.0 tok/s with ten expert layers on CPU. A later Istos build processed **3,639–3,677 input tok/s** on shuffled 4,096-token prompts with no prefix reuse. Only Istos ran that later test. [Placement and prompt benchmarks](docs/BENCHMARKS.md#qwen4-prompt-processing-and-generation)
- **Flash-Next and Strata.** With IQ3_S weights, Istos finished 24 reasoning questions in **123.5 s** on average against Strata’s 148.7 s. Both scored 24/24 on both passes. [Time to answer and numerical agreement](docs/BENCHMARKS.md#flash-next-correctness-and-time-to-answer)
- **Flash-Next memory and latency.** Mixed-bit Pack A reduced peak host RAM from 33.9 to 21.9 GiB on a [329-question test](docs/BENCHMARKS.md#speed-and-host-memory-on-larger-question-sets) and took longer to finish. In a separate [conversation test](docs/BENCHMARKS.md#multi-turn-latency), IQ3_S delivered the first token in 0.42–0.98 s on 20 warm follow-ups.

## Credits and license

- **Niko1221 and the Strata contributors** developed the original engine and serving stack. Istos uses selected Strata CPU and CUDA kernels, GGUF loading code, memory and file-I/O helpers, and speculative-drafting routines. Strata also provided the Flash-Next numerical reference. Istos implements layer execution, expert placement and scheduling, adaptive caching and trellis execution. [Strata](https://github.com/Niko1221/Strata) · [Vendored sources and provenance](vendor/strata/VENDORED.md)
- **llama.cpp and ggml contributors** provide the tensor library, quantized CPU operations and CUDA matrix-multiplication code used in the build. llama.cpp also served as the independent Qwen4 reference. [Pinned upstream revision](https://github.com/ggml-org/llama.cpp/commit/3cf03257f219afbe7334045ff7c6a06ac68c627d)
- **The Qwen team** created the Qwen model families. The tested Flash-Next checkpoint was assembled by SC117 from ISTA-DASLab’s GSQ/RCO work and orcarouter’s abliterated tensors. The Qwen4 tests used prepared SC117 IQ3_XXS weights and, for the earlier comparison, SC117’s abliterated version of Unsloth’s UD-Q4_K_M. [Flash-Next checkpoint and credits](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) · [Qwen4 UD checkpoint and credits](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)
- **The QTIP and YAQA authors** contributed trellis quantization and adaptive-rounding methods used in developing the experimental packs. [QTIP](https://arxiv.org/abs/2406.11235) · [YAQA](https://arxiv.org/abs/2505.22988)
- **Qwen, DeepSeek and the Delta contributors** provide reference model architectures and routing formulas. The [model guide](docs/MODEL_AREAS.md) and [MTP tools](tools/mtp/README.md) describe the relevant checkpoints and conversion steps.
- **Sean Barrett and the stb contributors** provide the [image decoder and license](tools/vision/third_party/stb_image.h). The [vision guide](tools/vision/README.md) credits the preprocessing and encoder references.
- **Resemble AI** developed the Chatterbox Nano speech model used by the experimental native speech path. [Chatterbox Nano](https://huggingface.co/ResembleAI/chatterbox-nano)

Istos Engine uses the MIT license. The bundled Strata and ggml sources retain their own notices. Model weights are distributed under their respective licenses. [Istos license](LICENSE) · [Strata license](vendor/strata/LICENSE) · [ggml license](vendor/strata/third_party/ggml/LICENSE)
