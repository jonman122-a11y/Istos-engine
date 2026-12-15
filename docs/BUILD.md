# Windows developer guide

Build the native Istos backend from source. For a first check without weights or an NVIDIA GPU, follow the shared setup and run the [CPU tests](#cpu-tests). For text generation, build the executable for your model.

**For inference**, bring a compatible model, prepared expert pack, tokenizer and expert profile. The source release omits model weights, pack exporters and evaluation inputs. A stock GGUF alone is insufficient. [Check the Qwen4 input requirements](MODEL_AREAS.md#serve-a-prepared-qwen4-pack) before building.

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
