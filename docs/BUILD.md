# Windows developer guide

Build the native Istos backend from source. For a first check without weights or an NVIDIA GPU, follow the shared setup and run the [CPU tests](#cpu-tests). For text generation, build the executable for your model.

**For the CUDA builds**, bring a compatible model, prepared expert pack, tokenizer and expert profile. The source release omits model weights, pack exporters and evaluation inputs. A stock GGUF alone is insufficient. [Check the Qwen4 input requirements](MODEL_AREAS.md#serve-a-prepared-qwen4-pack) before building.

**For CPU-only generation**, follow the [standalone IQ3_XXS guide](../src/cpu/README.md). That build uses its own llama.cpp revision and reads a verified pair of original GGUF files. The top-level CPU test build below has a different purpose.

## Shared setup

Open an x64 Developer PowerShell for Visual Studio 2022 with C++ build tools, Git, CMake 3.26 or newer and Ninja. For the RTX 3090 build below, install CUDA Toolkit 13.0 with `nvcc` on `PATH`. Keep both repositories in the same parent directory. Run the commands below in one shell so that each build uses the same pinned llama.cpp checkout.

```powershell
git clone https://github.com/jonman122-a11y/Istos-engine.git
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp switch --detach 3cf03257f219afbe7334045ff7c6a06ac68c627d
Set-Location Istos-engine
$ggmlSource = (Resolve-Path ../llama.cpp).Path
```

## Qwen4

```powershell
cmake -S . -B build-qwen4 -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=QWEN4_35B
cmake --build build-qwen4 --parallel 2
```

Run `build-qwen4/istos-qwen4.exe` with the [prepared pack example](MODEL_AREAS.md#serve-a-prepared-qwen4-pack). The example uses UD-Q4_K_M. For the IQ3_XXS path, supply the matching assets and [draft runtime](../tools/mtp/README.md), then follow the [MTP and split-head settings](MODEL_AREAS.md#qwen4-draft-and-decode-settings).

The native executable speaks the Strata protocol over standard input and output. Use the [Strata front end](https://github.com/Niko1221/Strata) for HTTP.

## General Vulkan engine

This engine needs neither CUDA nor llama.cpp. Install a Vulkan SDK, Python 3.11 or newer, CMake and Ninja, open an x64 Visual Studio Developer Command Prompt and run:

```powershell
.\build-any.cmd
.\build-any\istos-any.exe --self-test
```

The build compiles about 900 shader variants and takes several minutes. [Run it and see what it supports](../src/any/README.md).

## GTX 1060 with 6 GiB

Use a separate x64 Developer PowerShell with **CUDA 12.9** first on PATH and the same pinned ggml checkout as in [Shared setup](#shared-setup). Keep its DLLs separate from CUDA 13. The Pascal build is an experimental native text backend for a prepared Qwen4 IQ3_XXS pack. Select exactly `61-real` in its own build directory. Mixed architecture builds, Flash-Next, FP8 and Trellis are outside this path.

```powershell
$ggmlSource = (Resolve-Path ../llama.cpp).Path
$nvcc = (Get-Command nvcc.exe).Source
& $nvcc --version
cmake -S . -B build-pascal -G Ninja "-DQE_GGML_DIR=$ggmlSource" "-DCMAKE_CUDA_COMPILER=$nvcc" -DCMAKE_BUILD_TYPE=Release -DQE_CUDA=ON -DQE_CUDA_ARCH=61-real -DQE_MODEL=QWEN4_35B -DQE_TESTS=OFF
if ($LASTEXITCODE -ne 0) { throw 'Pascal configuration failed' }
cmake --build build-pascal --target istos --parallel 2
```

The [development check](BENCHMARKS.md#smaller-systems) used a 64 GiB host, an AVX2 CPU and over 5 GiB of available VRAM. These are the settings for that specific test. The 28 GiB allocation covers host experts only. The 3 GiB card and a 16 GiB host have no equivalent result. Prefer the [CPU backend](../src/cpu/README.md) on smaller systems. A cold start can generate substantial disk traffic.

In the same shell, supply the **prepared** [model inputs](MODEL_AREAS.md#serve-a-prepared-qwen4-pack) and start without drafting or adaptive swaps. The compact profile runs missed experts on the CPU. After `READY`, use the Strata text protocol. The executable has no chat window.

```powershell
$model = Read-Host 'Path to prepared IQ3_XXS first shard'
$ple = Read-Host 'Path to the matching PLE GGUF'
$pack = Read-Host 'Path to the prepared expert pack'
$profile = Read-Host 'Path to the matching expert profile'
$env:QE_SETTINGS = 'none'
$env:QE_LOG = '0'
$env:QE_GRAPHS = '0'
$env:QE_PROMPT_CHUNK = '256'
$env:QE_PROMPT_KEEP_FREE_MIB = '1300'
$env:QE_CONV_CHECKPOINTS = '0'
$env:QE_CHECK_FINITE = '1'
$env:QE_HEAD_SPLIT = '0'
$env:QE_PLE_IO = 'mmap'
$env:QE_WARM_FILE_CACHE = '0'
$env:QE_WS_TRIM_BELOW_GIB = '6'
$env:QE_WS_TRIM_MODE = 'regulate'
$env:QE_HANG_SECONDS = '300'
$env:STRATA_Q6_PACKED = '0'
$env:STRATA_Q8_PACKED = '0'
$env:STRATA_FORCE_ISA = 'avx2'
$env:STRATA_FORCE_AVX2 = '1'
$env:STRATA_IQ_MT_MIN = '1'
$serveArgs = @(
    '--serve', '--native', $model, '--ple-gguf', $ple, '--pack', $pack,
    '--expert-profile', $profile, '--expert-cache', '960', '--max-context', '4096',
    '--kv', 'int8', '--spec', '2', '--spec-min-p', '0', '--suffix-draft', '0',
    '--lookup-chain', '0', '--resident-budget-gib', '28', '--pcie-frac', '0'
)
.\build-pascal\istos-qwen4.exe @serveArgs
```

Close the shell before switching toolkits or testing other profiles.

## Flash-Next

Each model uses a separate executable. To build `build-flash/istos.exe`, run these commands in the same shell.

```powershell
cmake -S . -B build-flash -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=FLASH_NEXT
cmake --build build-flash --parallel 2
```

## CPU tests

The [unit tests](../tests/unit) use synthetic inputs and run without a GPU or model weights. Install Python 3.11 or later before configuring to include the CLI and process tests. Add `-DQE_VISION=ON` to include vision preprocessing.

```powershell
cmake -S . -B build-cpu -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=OFF -DQE_TESTS=ON
cmake --build build-cpu --parallel 2
ctest --test-dir build-cpu --output-on-failure
```


## Image model inspection

The CPU test build includes a standalone reader for safetensors headers. Use trusted local files. Run `build-cpu/istos-image.exe inspect --width 1024 --height 1024 model.safetensors` to report family, tensor types and sizes. For Z-Image, it also checks expected tensor shapes and estimates work per step assuming 128 caption tokens. Each dimension must be a multiple of 16 between 16 and 8192. Exit 0 means every file passed the applicable checks, 1 means at least one failed or was unrecognized, and 2 indicates incorrect usage. It does not verify weight values or generate images.
