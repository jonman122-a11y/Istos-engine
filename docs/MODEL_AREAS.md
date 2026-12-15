# Model builds and serving

Istos compiles its kernels for a specific model geometry. Build one executable for each model you want to serve.

| Model | CMake `QE_MODEL` | Executable | Layers | Routed experts per layer | Experts selected per token per layer | Embedding width | Expert hidden width |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | `FLASH_NEXT` | `istos.exe` | 48 | 512 | 10 | 2,560 | 640 |
| Qwen4-35B-A3B | `QWEN4_35B` | `istos-qwen4.exe` | 40 | 256 | 8 | 2,048 | 512 |

Flash-Next supports native IQ3_S and experimental trellis packs, model-assisted speculative decoding, image embeddings and residual adapters. The Qwen4 path supports native text decoding and batched prompt processing. Its kernels use the Qwen4 router width, attention geometry and n-gram tables. Qwen4 also supports native MTP drafting and resident Trellis decoding with prepared packs. See the [Qwen4 settings](#qwen4-draft-and-decode-settings) and [standalone vision encoder](../tools/vision/README.md).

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

## Qwen4 draft and decode settings

For a prepared IQ3_XXS target, substitute its own compatible pack, model shards and profile in the launch example. The expert layout and the target tokenizer must match the draft. A prepared GGUF alone does not replace the companion runtime files. When the n-gram table is separate, set `--ple-gguf` to that file. The loader can also map the table in a shared model file.

For native MTP, generate a draft directory with the [MTP tools](../tools/mtp/README.md). Change the existing `--spec` value to `3`, keep suffix drafting off and add `--mtp <runtime-directory>`. The three rows cover the target anchor and up to two draft proposals. The verifier checks the proposals with the target. The supplied shortlist affects the draft probability distribution and can change how often it proposes a second token. Use only a trusted shortlist of valid token IDs for the target model.

Qwen4 also accepts a compatible BF16 DFlash2 directory through `--dflash2`. Choose one drafter per process. DFlash2 requires `--spec` from 2 through 8 and zero `--spec-min-p`. Parked conversation checkpoints are disabled for this path because they omit its sliding draft state. Treat it as an optional alternative and validate continuation behavior for your workload. The published measurements focus on MTP.

On eligible Q6_K heads, `QE_HEAD_SPLIT=1` enables the two-pass output head. It handles up to three rows and supports greedy selection or eligible top-k sampling up to 20 with neutral penalties, no bias and zero min-p. Other paths, including DFlash2, use the dense head. `QE_HEAD_SPLIT=shadow` checks the candidate against dense results while keeping the dense output. Leave this off when VRAM is tight.

## Local runtime controls

On Windows, point `QE_SETTINGS` at a trusted JSON file. Set it to `none` to skip the file. By default Istos looks one directory above the executable folder in `settings/istos-settings.json`. Entries in `models` override the `engine` section. Environment variables take precedence over both. Restart the process after making changes. This example opts into the split head only for Qwen4.

```json
{
  "engine": { "QE_HANG_SECONDS": 300 },
  "models": { "Qwen4-35B-A3B": { "QE_HEAD_SPLIT": 1 } }
}
```

- The Windows watchdog exits with code 75 after 300 seconds without progress during work. It ignores idle request waits. Set `QE_HANG_SECONDS=0` to disable it for workloads that legitimately spend long periods waiting on the device.
- On Windows the working-set manager tries to release file-backed pages when available memory falls below 6 GiB. `QE_WS_TRIM_BELOW_GIB=0` disables trimming. The setting does not impose a hard memory limit.
- The native backend uses int8 KV. Use `QE_CONV_CHECKPOINTS`, `QE_CONV_CHECKPOINT_MIN` and `QE_CONV_CACHE_MIB` for conversation checkpoint controls. Startup diagnostics identify ignored compatibility flags.
- The Windows status block is local to the session. The public build leaves the disk journal disabled by default. To enable it set `QE_LOG=1` and point `QE_LOG_DIR` at a dedicated local directory outside the checkout. Rotation prunes older matching journal files. Only enable `QE_LOG_STDERR=1` when you can store diagnostic text securely. It can include paths and request-derived error details. Keep these files private.

## DeepSeek CPU tools

The Windows build includes a CPU utility for DeepSeek-V4.1-Flash-1017. Run `istos-deepseek inspect --native <shard>` to check the shard metadata, tensor shapes and estimated placement. The [dequantizer](../src/areas/deepseek41/ds41_dequant_cmd.cpp) and [T16 check](../src/areas/deepseek41/ds41_t16_cmd.cpp) expose CPU reference operations. This utility cannot generate tokens.

The separate `istos deepseek-router` command reads one row of 384 bias values followed by rows of 384 projected text logits. It returns six expert IDs and weights per row. The [synthetic test](../tests/link/test_deepseek_router_cli.py) includes an optional PyTorch comparison. The reference follows the [DeepSeek gate](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py) and [Delta routing graph](https://github.com/musicurgy/delta-inference-engine/blob/2224a2dd40d2b05f81c992d60b7dc9d8203d3207/tools/v41/engine/ds41_dense.cpp).

For delegated text generation, the Windows `istos deepseek --worker <absolute-path-to-worker.exe> -- <worker-arguments>` command launches an operator-supplied executable. Only use a trusted compatible worker. It owns model execution, tokenizer requirements and CUDA usage. Istos supervises the process and passes an expert arena limit from 0 to 28 GiB. The offline worker test uses a synthetic executable.
