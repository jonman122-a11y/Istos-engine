# Model builds and serving

Istos compiles its kernels for a specific model geometry. Build one executable for each model you want to serve.

| Model | CMake `QE_MODEL` | Executable | Layers | Routed experts per layer | Experts selected per token per layer | Embedding width | Expert hidden width |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | `FLASH_NEXT` | `istos.exe` | 48 | 512 | 10 | 2,560 | 640 |
| Qwen4-35B-A3B | `QWEN4_35B` | `istos-qwen4.exe` | 40 | 256 | 8 | 2,048 | 512 |

Flash-Next supports native IQ3_S and experimental trellis packs, model-assisted speculative decoding, image embeddings and residual adapters. The Qwen4 path supports native text decoding and batched prompt processing. Its kernels use the Qwen4 router width, attention geometry and n-gram tables. Qwen4 draft-head decoding, trellis, vision and adapter training are outside the tested configuration.

## Build the Qwen4 executable

Follow the Windows prerequisites in the README, including the pinned sibling llama.cpp checkout. From the Istos repository in the same Developer PowerShell, build Qwen4 into its own directory. [Windows build instructions](../README.md#build-on-windows)

```powershell
$ggmlSource = (Resolve-Path ../llama.cpp).Path
cmake -S . -B build-qwen4 -G Ninja "-DQE_GGML_DIR=$ggmlSource" -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_MODEL=QWEN4_35B
cmake --build build-qwen4 --parallel 2
```

Launch the matching executable directly, or place both executables from the same revision side by side. When `--serve` receives a `--native` GGUF, it checks the model geometry before loading. If the sibling matches, the first process starts it with the original arguments and standard handles, then returns its exit code. A missing sibling or an unsupported geometry produces a startup error before `READY`. [Dispatch implementation](../src/engine/model_area.cpp)

## Serve a prepared Qwen4 pack

The Windows tests used a prepared UD-Q4_K_M GGUF. An offline conversion first split and reordered the fused QKV and recurrent tensors for this loader. The resulting shards were packed with Strata’s `tools/iq_pack.py --compat-bf16`. That first conversion, the prepared pack and the neutral expert profile used in the tests are separate inputs to this source release. A stock GGUF download alone is insufficient. [Checkpoint used in testing](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)

Replace the example paths with your assets. `--native` selects the first prepared shard and `--ple-gguf` selects the GGUF containing the n-gram tables, which was the same shard in the tested layout. `--expert-cache` counts GPU expert slots. `--resident-budget-gib` controls host expert residency in GiB and leaves other process allocations outside that budget.

```powershell
$model = '.\models\qwen4\prepared-00001-of-00002.gguf'
$serveArgs = @(
    '--serve', '--native', $model, '--ple-gguf', $model,
    '--pack', '.\models\qwen4\pack', '--expert-profile', '.\models\qwen4\profile.bin',
    '--expert-cache', '8000', '--max-context', '8192', '--kv', 'int8',
    '--resident-budget-gib', '28', '--spec', '2', '--suffix-draft', '0'
)
.\build-qwen4\istos-qwen4.exe @serveArgs
```

The example starts the native backend with the 8,000-slot benchmark configuration on a 24 GB RTX 3090. After it announces `READY`, it accepts the Strata serving protocol on standard input. Use Strata’s Python front end for HTTP requests. The original tests used a neutral Qwen4 expert profile, so placement can behave differently with a profile learned from routed traffic. [Measured throughput and score agreement](BENCHMARKS.md) · [Strata front end](https://github.com/Niko1221/Strata)
