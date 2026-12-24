# Istos CPU for Qwen4 IQ3_XXS

Experimental Windows x64 console and Istos text-pipe backend. A supported CPU has AVX2, FMA, F16C, BMI2 and operating-system AVX support. The pinned llama.cpp graph supplies CPU inference and the tokenizer. Istos handles input framing, generation limits, cancellation and working-set control.

## Build

Use Python 3.12, Git, MSVC 2022 x64, CMake 3.26 or newer and Ninja. Open a Visual Studio Developer PowerShell configured for x64 and run these commands from `src/cpu`. Use a fresh build directory outside both source checkouts.

The local llama.cpp checkout must contain [upstream commit `d2640767401fd480bd939b18209b460b57a648a4`](https://github.com/ggml-org/llama.cpp/commit/d2640767401fd480bd939b18209b460b57a648a4) with the `qwen4exp` graph and extended llama APIs. The build takes the source from the pinned commit. Confirm that the object exists before building.

```powershell
$llamaSource = Read-Host 'Path to the pinned llama.cpp checkout'
$build = Read-Host 'Path to a fresh build directory'
git -C $llamaSource cat-file -e 'd2640767401fd480bd939b18209b460b57a648a4^{commit}'
if ($LASTEXITCODE -ne 0) { throw 'The pinned llama.cpp commit is missing' }
python .\build.py --llama $llamaSource --build $build --cmake (Get-Command cmake.exe).Source --ninja (Get-Command ninja.exe).Source
if ($LASTEXITCODE -ne 0) { throw 'The Istos CPU build failed' }
$istosCpu = Join-Path $build 'istos-cpu.exe'
python .\test_cpu.py $istosCpu (Get-Command dumpbin.exe).Source
if ($LASTEXITCODE -ne 0) { throw 'Offline CPU checks failed' }
cl.exe /nologo /std:c++20 /W4 /WX /EHsc /MT "/Fo$build\test_working_set.obj" "/Fe$build\test_working_set.exe" test_working_set.cpp
if ($LASTEXITCODE -ne 0) { throw 'Working-set test build failed' }
& (Join-Path $build 'test_working_set.exe')
if ($LASTEXITCODE -ne 0) { throw 'Working-set tests failed' }
& $istosCpu --memory-check
```

The build disables eager prefetch and requires direct mapping for file-backed weights. It seals generated dependency sources and requires a fresh build directory if they or the build script change. The dependency compiles as C++17 and the Istos backend as C++20. The build works from local sources and has no CUDA or runtime downloads. Distribute the Istos and pinned llama.cpp MIT notices with the binary. The dependency's license is extracted as `llama-src/LICENSE` in the build directory.

An existing offline source archive produced by this builder can be supplied with
`--llama-archive` in place of `--llama`. The builder verifies its length and SHA-256 before
extracting it. Use a fresh build directory when switching backends.

## Optional Vulkan build

Install the Windows x64 Vulkan SDK with headers, `vulkan-1.lib` and `glslc.exe`.
The executable also needs the system Vulkan loader and a working driver.
Repeat the CPU build command with a separate, short build path and add
`--vulkan-sdk $sdk`, where `$sdk` is the SDK root. The resulting executable is
`istos-vulkan.exe`. Pass its path to `test_cpu.py` with `--vulkan` for an offline
import and interface check.

Run `istos-vulkan.exe --vulkan-probe` locally to check for an eligible discrete
Vulkan 1.2 device with 16-bit storage, compute support and a reported memory
budget. The probe reports an adapter and driver key. Keep its output local.
Set `ISTOS_VK_EXPECT` to that key and `ISTOS_VK_LAYERS` to one of `1`, `4`, `8`,
`16` or `32`. Start the worker with `--serve --ctx 1024 --threads 4 --batch 16`
and the verified model pair. Refresh the key after a driver change.

Offload uses a suffix of the 40 target blocks. The output head, draft tail and
KV cache remain outside that suffix. Startup requires 5 GiB of available host
RAM and a reported VRAM budget of 512 MiB per block plus 1 GiB. Tensors that
the Vulkan backend cannot run remain on the CPU. `VKOPS` reports matrix work
counted in the Vulkan graph for prompt and decode. Compare complete output IDs
and stop reasons against the CPU worker before timing. The offline executable
checks require neither a model nor a Vulkan device.

## Model files

Use the following two original GGUFs. The IQ4_NL PLE table is the numbered second shard of the listed UD download.

| Input | Exact bytes | SHA-256 |
| --- | ---: | --- |
| [SC117 IQ3_XXS main shard](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/blob/ac68b840a8237d8f47931776bf4055caddd5d895/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf) | 15,537,914,144 | `2904df7370cc8d29e40ed27c240528baee0c058b63bc128181b5a6f15a825be2` |
| [SC117 IQ4_NL PLE table](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/blob/4d8ae58fb4b3d26bba0f1e28ba948d7f6b3f8ff3/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Verify the hashes with PowerShell `Get-FileHash -Algorithm SHA256 -LiteralPath $file` before use. The executable checks the sizes and the joined model's geometry. Use the original GGUF tokenizer and files directly, without an expert pack.

## Run

Put the files at `models/IQ3_XXS.gguf` and `models/PLE-IQ4_NL.gguf` relative to the current directory, or supply both paths.

```powershell
$mainGguf = Read-Host 'Path to the verified IQ3_XXS model'
$pleGguf = Read-Host 'Path to the verified IQ4_NL table'
& $istosCpu --chat --native-gguf $mainGguf --ple-gguf $pleGguf
```

- `--chat` handles one prompt at a time and starts fresh for each reply. Each reply can generate up to 64 tokens within the context budget. Enter `/quit` to exit.
- `--serve` uses the Istos line protocol on stdin and stdout. Send `GEN <max_new> ckpt=0 <comma-separated token IDs>` with the entire rendered conversation each time. Budget the full prompt and requested output plus eight positions. The backend clears sequence state for each request. Over-budget requests return ERR and the pipe remains open. Send QUIT to exit.
- `--smoke` loads the model and checks for an exact OK with a natural stop. It has a 300-second model-process limit.
- `--self-test`, `--phase-check` and `--memory-check` use no GGUFs. The first two check protocol behavior and linked CPU graph arithmetic. Run the memory check from the same account and launcher as the model process.

Send `GEN <max_new> ckpt=0 <comma-separated token IDs>` for fresh execution. Always send the entire rendered history. Budget the full prompt and requested output plus eight positions within the advertised context, even on a cache hit. An over-budget request returns ERR and leaves the pipe open.

On ordinary CPU builds Desktop Automatic enables `--prefix-cache aligned` and `--greedy avx2` through worker-only environment settings. Direct runs default to `--prefix-cache off` and `--greedy scalar`. Explicit options win. The vector scan rejects nonfinite rows and chooses the first tied winner. Only the vector translation unit requires the extra compiler flag. The same AVX2 hardware check applies.

The optional `--prefix-cache aligned-branch` (Desktop's CPU branch setting) keeps up to two foreground checkpoints for edited conversations. Restoration tries the longest matching aligned prefix first. Replacement can be skipped when free physical memory falls below the reserve. The existing 64 MiB total covers retained and in-progress snapshots. Reset clears both conversation checkpoints. This setting does no background inference.

The cache requires `INFO cpu_prefix=1`. With `ckpt=1` (the GEN default), reuse is limited to exact prompt tokens at full batch boundaries with at least one position left to process. `RESUME` and DONE report restored positions, never a promise of a successful save. The previous snapshot survives failed replacement. The normal and branch modes share a 64 MiB cap across all serialized buffers. `ckpt=0` clears conversation reuse and bypasses the cache. Send `RESET` between conversations and wait for `RESET OK` before continuing. This clears the foreground snapshot and active context. Only a batch-aligned prefix of the fixed built-in public system text can survive. No serialized conversations are written to disk.

The model-free `--self-test` exercises parser boundaries, reuse after a rejection, checkpoint rollback and greedy selection.

### Optional low-memory CPU experiments

Desktop's **CPU · idle preparation** option prepares the next prompt while you are not typing. A direct worker can set the switch itself before startup. Automatic and Stock leave them off.

* `ISTOS_CPU_IDLE=1` enables a larger foreground cache only in aligned, batch-16 serve mode on the ordinary CPU worker with a verified 8 GiB hard working-set limit. `INFO conversation_cache_mib` reports the ceiling, up to 256 MiB across the public header, saved foreground and uncommitted replacement. Before allocating beyond 64 MiB, Istos must see a valid RAM reserve and at least 256 MiB of additional headroom after the allocation in physical RAM above the reserve, system commit and the 4 GiB process commit limit. Otherwise it skips that save. The last good snapshot remains available.
* The same option allows idle processing through the Desktop feedback channel. After 1.5 s of silence it can prepare at most 128 additional tokens, in full batches on the serve thread. A fresh CPU or firmware-zone reading of at most 70 °C, no cooling request and spare RAM are required. Without these signals it skips speculative work. A new command can wait for one batch. No automatic sending, sampling or tool use takes place.

Preparation replays complete prompt batches and checks the actual next token prefix and native position before reuse. Edits, different rendering and retokenization can turn a prediction into a miss. An incomplete batch never becomes a reusable prefix. With `ckpt=0` only the immutable public header can be prepared. Its length is determined locally from the tokenizer. No portable state file is loaded. `RESET` clears private idle work along with foreground history. `--profile phases` includes the candidate snapshot size and remaining capacity for diagnosing cache misses.

## CPU 03 batch and timing controls

`--batch 16`, `--batch 32` and `--batch 34` set the outer prompt chunk and both library batch limits. A 34-token prompt takes three, two or one forward passes respectively. Normally each chunk requests its final logits. For controlled tests only, set `ISTOS_CPU_PROMPT_HEAD=last` on the ordinary CPU worker to skip unused logits before the final batch of an uncached prompt of at least 96 tokens. Desktop leaves this experiment off. Check the exact greedy output and stop reason per input because graph shapes can change rounding.

`--profile phases` is optional. After a completed request, stderr reports two numeric lines for prefill and decode. Decode excludes the first ID. The normal protocol stays on stdout. The CPU build instruments the pinned graph loop in a fresh extraction. MSVC thread-local counters observe worker zero through the existing dispatch and barriers. The graph, fusions and worker count are unchanged. Compare on and off within this build to estimate overhead.

Defaults are four threads, 256 context positions, FP16 KV, 16-token prompt chunks and greedy generation. Select `--threads` from 1 to 4, `--ctx` from 256, 512, 1024 or 2048, and `--batch` from 16, 32 or 34 in model modes. Context limits are reported in INFO and READY. This backend supports greedy text generation. Sampling, logit bias, adapters,
drafting, scoring and images are unsupported.

The ordinary CPU worker accepts `--prefix-cache aligned` or
`--prefix-cache aligned-branch` with `--serve`. Both modes require whole prompt
history on each GEN. Use `ckpt=1` (the default) to allow exact reuse at prompt
batch boundaries. Wait for `RESET OK` after sending `RESET` between
conversations. Reset discards conversation checkpoints and active context.
Only a batch-aligned match against the built-in public system text can survive.
`ckpt=0` clears conversation reuse and bypasses the cache. No checkpoint is
written to disk. Retained and in-progress snapshots share a 64 MiB limit.
Branch mode keeps up to two foreground checkpoints and may skip replacement
under memory pressure. The worker advertises `INFO cpu_prefix=1` when enabled
and reports restored positions with `RESUME` and `DONE`.

The ordinary worker defaults to `--prefix-cache off` and `--greedy scalar`.
`--greedy avx2` selects the vector scan. Both selectors choose the first equal
maximum and reject nonfinite rows.

## Memory and measurements

Use local SSD storage. Windows maps about 25.2 GiB of model files on demand. Before loading, the process checks for at least 4 GiB of available physical memory before and after verifying a hard working-set maximum. It preserves the current minimum and honors a confirmed 3–8 GiB hard maximum. Otherwise it tries 8, 6, 4 and 3 GiB in order, as the original minimum permits. An uncertain limit stops startup. The process repeats admission even after a successful model-free check.

The CPU worker starts with a 3 GiB free-RAM trimming target. Set
`QE_WS_TRIM_BELOW_GIB` to an integer from 4 to 8 to request a higher base.
Adaptive trimming can add up to 2 GiB under pressure, with the target
limited to half of physical memory. Set `QE_WS_TRIM_ADAPTIVE=0` for a fixed
target. The optional `--limited-ws` build flag limits the worker to 7 GiB
and honors a verified smaller cap.

The working-set cap and trimming target do not bound operating-system file cache, disk reads or total system commitment. A watchdog exits with code 4 below 1.5 GiB available memory, above 4 GiB private committed memory, above 9 GiB of working set or after the smoke timeout. Interactive and pipe modes have no elapsed-time limit. Larger contexts need physical memory and timing checks on the target PC.

Use `--profile phases` to report prefill and decode separately on stderr. Decode timing excludes the first generated ID. The timers include waits inside the graph, so avoid adding reported barrier time again. Use unprofiled wall time for performance comparisons. A changed prompt batch can change graph arithmetic. Compare full output IDs and stop reasons across settings. Exact parity with the CUDA engine has not been established.
