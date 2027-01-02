# Benchmark record

The project measured these builds on Windows 11 with a Ryzen 7 9800X3D and one 24 GB RTX 3090. The December 5 snapshot and subsequent development runs used different builds. Start with the [Qwen4 CUDA and Vulkan results](#qwen4-on-an-rtx-3090). See also the [Qwen4 decode experiments](#qwen4-decode-experiments), [code and prose test](#qwen4-code-and-prose) or [serving checks](#qwen4-serving-checks) for the recent IQ3_XXS results. The tables preserve aggregate results. Exact replay of the reasoning scores requires the original held-out prompts, grading keys and experimental Pack A weights.

## Qwen4 on an RTX 3090

### Desktop 3.9 matched comparison

**CUDA was faster to the first token. Vulkan generated the rest of the reply faster.** With 119,054 input tokens and 1,792 output tokens per pass, prompt processing dominated total time. The result can change with shorter prompts or longer replies.

| Engine | Drafting | 4,096-token input (tok/s) | Decode (tok/s) | Full set (s) |
| --- | --- | ---: | ---: | ---: |
| CUDA | Off | 4,532.5 | 168.6 | 35.68 |
| CUDA | On | 4,471.9 | 266.9 | 31.95 |
| Vulkan | Off | 3,478.3 | 186.0 | 42.83 |
| Vulkan | On | 3,376.1 | 311.7 | 40.07 |

#### Prompt processing in input tokens per second

The column labels indicate whether drafting was enabled. Both engines reported zero reused tokens.

| Prompt length | CUDA off | CUDA on | Vulkan off | Vulkan on |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 4,270.6 | 4,218.5 | 3,504.8 | 3,389.2 |
| 4,096 | 4,532.5 | 4,471.9 | 3,478.3 | 3,376.1 |
| 20,000 | 4,788.8 | 4,776.6 | 3,627.2 | 3,540.5 |
| 64,862 | 4,796.5 | 4,759.0 | 3,611.6 | 3,486.4 |

#### Time to first token in milliseconds

Measured at the client from sending the input to receiving the first token. Lower is faster.

| Prompt length | CUDA off | CUDA on | Vulkan off | Vulkan on |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 703 | 712 | 871 | 902 |
| 4,096 | 904 | 916 | 1,198 | 1,241 |
| 20,000 | 4,177 | 4,189 | 5,556 | 5,711 |
| 64,862 | 13,524 | 13,630 | 17,982 | 18,630 |

#### Generation in output tokens per second

Measured from the first token to the last, excluding the first token from the count.

| Prompt length | CUDA off | CUDA on | Vulkan off | Vulkan on |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 170.4 | 253.6 | 187.1 | 335.0 |
| 4,096 | 170.8 | 290.4 | 186.4 | 358.9 |
| 20,000 | 168.3 | 288.3 | 186.9 | 299.5 |
| 64,862 | 161.2 | 221.4 | 181.2 | 236.3 |

#### Total seconds per request

With drafting on, Vulkan narrowly led at 3,000 tokens on average. That lead came from the planning prompt. CUDA finished the 3,000-token code request sooner and led on both tasks at 4,096 and 20,000 tokens. The longest prompt had only a planning task.

| Prompt length | CUDA off | CUDA on | Vulkan off | Vulkan on |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 2.20 | 1.72 | 2.23 | 1.66 |
| 4,096 | 2.40 | 1.80 | 2.57 | 1.95 |
| 20,000 | 5.69 | 5.07 | 6.92 | 6.56 |
| 64,862 | 15.11 | 14.78 | 19.39 | 19.71 |

#### How we tested

- We ran the two [Windows Preview 3.9](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.9) workers on the same RTX 3090 (driver 610.88), one request at a time. Both used SC117 Qwen4-35B-A3B IQ3_XXS, the same token IDs and lookup tables, greedy generation, a 73,728-token window and int8 KV.
- Each pass used one synthetic planning task and one Python task at each of 3,000, 4,096 and 20,000 tokens, plus a 64,862-token planning task. Each request had a distinct first token and zero reused prefix tokens. All 56 replies reached 256 tokens. We excluded model loading and a 1,024-token warm-up prompt per load.
- We tested CUDA off, Vulkan on, CUDA on and Vulkan off, then reversed both the settings order and prompt order with fresh loads. Rates divide pooled tokens by total time. The full-set column averages the two sums of request times. All generation rates use the same client clock. Prompt rates use the worker timers, which can differ slightly in where they stop.
- CUDA used the same 9,400 expert-cache setting and optimized kernels in both settings. Its native MTP drafter could propose three extra tokens. Vulkan used a 1,024 MiB reserve and its trained 40,000-token drafter with up to three proposals and the default context-copy option. Qwen4 verified proposals in both engines. The drafting comparison includes the different helpers each engine ships with.
- All seven generated token sequences matched between drafting on and off for each engine in both passes. None matched across engines. This test measures speed and repeatability. We did not grade answers.

## Earlier Qwen4 development measurements

These measurements come from development builds of Istos running Qwen4-35B-A3B. They describe single-stream engine speed after loading. Desktop startup, tool calls and time to a correct answer are separate measurements. The CUDA and Vulkan experiments used different workloads, context windows and drafters.

### CUDA with native multi-token prediction

On December 23, 2026, each run used eight 64-token prompts with greedy generation capped at 256 new tokens per prompt. The benchmark divided the total tokens after the first token of each reply by total decode time, then averaged the run rates. Ranges in parentheses show the slowest and fastest runs.

| Weights | Runs per setting | Drafting off (tokens/s) | Drafting on (tokens/s) |
| --- | ---: | ---: | ---: |
| IQ3_XXS | 4 | 180.0 (174.3–186.4) | 312.8 (302.2–324.6) |
| UD-Q4_K_M | 2 | 160.1 (159.3–160.9) | 260.3 (258.4–262.2) |

The engine used an 8,192-token window and an int8 KV cache. IQ3_XXS used the 9,400 expert-cache setting. UD-Q4_K_M kept 7,000 of 10,240 experts on the card. Native MTP proposed up to three extra tokens per step (`--spec 4`, `QE_SPEC_CUM=0.5`). The control used `--spec 2` with MTP, suffix drafting and lookup chains disabled.

IQ3_XXS produced matching token hashes with and without drafting. UD-Q4_K_M produced different hashes between the two settings. These are throughput tests. They did not grade the answers.

For prompt processing, the engine first read 4,096 tokens, then read a shuffled version of those tokens to limit reuse. The second reads averaged **4,270 input tokens/s** (4,151–4,402) over the four IQ3_XXS runs with drafting enabled.

### Vulkan with the trained Qwen4 drafter

On December 28, 2026, the general Vulkan engine ran IQ3_XXS with an int8 KV cache, a 73,728-token window and a 1,024 MiB reserve. We ran the engine with and without a trained drafter that uses a 40,000-token vocabulary, then reversed the order. Each fresh load started with a short warm-up. The engine reset the conversation before every prompt.

| Workload | Drafting off, runs 1 / 2 | Drafting on, runs 1 / 2 |
| --- | ---: | ---: |
| Three everyday questions | 189.5 / 195.7 tokens/s | 297.5 / 304.7 tokens/s |
| Two coding prompts | 190.9 / 196.2 tokens/s | 379.5 / 387.5 tokens/s |
| Read 20,000 input tokens | 4.9 / 4.9 s | 5.0 / 5.1 s |

Each everyday and coding reply had a 100-token cap. The generation rates divide the total reported output tokens by the total generation time for each category. The coding result covers two short samples. Longer projects and different prompts can produce different draft acceptance rates and speeds.

## Flash-Next correctness and time to answer

On November 26, 2026, Istos scored the same 36 token sequences as Strata using the SC117 Flash-Next IQ3_S checkpoint. With expert placement fixed, every one of the 12,644 target-token log probabilities agreed at the nine decimal places the engines reported. Separate serving checks exercised greedy and sampled generation, tool calls, residual adapters and image inputs.

On November 29, each configuration answered the same 24 reasoning questions twice. The first pass ran Strata, Istos IQ3_S and Istos Pack A, in that order. The second pass reversed it. Each cell below gives the summed request time for all 24 questions and the total number of generated tokens.

| Engine and expert weights | First pass | Reverse pass | Correct per pass |
| --- | ---: | ---: | ---: |
| Strata · native IQ3_S | 146.00 s / 5,948 tokens | 151.30 s / 6,206 tokens | 24/24 |
| Istos · native IQ3_S | 118.67 s / 5,618 tokens | 128.28 s / 5,618 tokens | 24/24 |
| Istos · mixed-bit trellis Pack A with recent-use cache | 130.84 s / 5,310 tokens | 131.62 s / 5,310 tokens | 24/24 |

The comparison held prompt order, greedy sampling and output limit fixed. Both Istos configurations used four-token speculative drafting. Strata also used its suffix drafter. The time comparison averages each engine’s two panel totals. The pooled generation rate follows the client’s convention of dividing all generated tokens by summed time after the first token. Peak host RAM is the sampled resident working set of the serving process tree. The energy figures below use GPU board power samples and exclude CPU power.

| Engine and weights | Time to first token, summed over 24 requests (passes 1 / 2) | Pooled generation | GPU energy per correct answer |
| --- | ---: | ---: | ---: |
| Strata · IQ3_S | 26.85 / 27.74 s | 50.1 tok/s | 1.404 kJ |
| Istos · IQ3_S | 22.18 / 24.75 s | 56.2 tok/s | 1.201 kJ |
| Istos · Pack A | 25.23 / 25.12 s | 50.1 tok/s | 1.321 kJ |

| Engine and expert weights | Time for 24 answers ↓ | Generation after first token ↑ | Peak host RAM |
| --- | ---: | ---: | ---: |
| Istos · native IQ3_S | **123.5 s** | **56.2 tok/s** | 28.54–29.29 GiB |
| Istos · mixed-bit Pack A | 131.2 s | 50.1 tok/s | **21.55 GiB** |
| Strata · native IQ3_S | 148.7 s | 50.1 tok/s | 28.10–28.46 GiB |

Istos IQ3_S finished the panel 16.9% sooner than Strata on average. Pack A saved 17.4 seconds per pass against Strata. Of that difference, its 767 fewer generated tokens account for about 15.3 seconds at Strata’s pooled generation rate. The rest comes from earlier first tokens. A single additional pass of Istos with uniform trellis experts and recent-use caching scored 24/24 in 124.92 s at 54.6 pooled tok/s.

On a separate 49-question Python semantics panel, both Istos and Strata scored 49/49 using the same IQ3_S weights, a 24 GiB host expert budget and a 3,800-slot cache setting. Across paired prompts, Istos had 13.4% higher prompt throughput and 12.9% lower time to first token. The generation-rate ratio was 1.022, with a 95% interval of 0.991–1.051.

### Speed and host memory on larger question sets

On November 30, each engine configuration ran each set once. Both used Istos and a 24 GiB host expert budget. That budget applies to expert storage, while the measured working set includes the serving processes’ other resident memory. The server reserved part of the generation allowance for the final answer. Pack A used adaptive expert placement. The IQ3_S runs followed the Pack A runs on a build with a fix specific to the packed execution path.

| Workload | Correct, IQ3_S / Pack A | IQ3_S total time | Pack A total time | Peak host RAM, IQ3_S / Pack A |
| --- | ---: | ---: | ---: | ---: |
| 142 hard questions | 142 / 142 | 1,524.5 s | 1,692.7 s | 33.3 / 21.9 GiB |
| 329 reasoning, Python and planning questions | 329 / 329 | 1,877.6 s | 2,184.5 s | 33.9 / 21.9 GiB |

Every graded request in those two configurations produced a final answer within its limit. On seven harder questions with a 6,144-token cap and no answer reserve, native IQ3_S submitted one correct final answer and Pack A submitted zero. Thirteen of the fourteen attempts hit the cap with no visible answer.

Cache capacity also changed the outcome. The Pack A rows above used a 3,800-slot setting. A later run at 4,700 finished the 329-question set in 1,951 s, scored 329/329 and raised sampled peak GPU memory on that set from 18.8 to 21.1 GB. Changing the cache also changed some generated answers under adaptive placement.

### Multi-turn latency

A synthetic 21-request panel began with a roughly 12,000-token system prompt and exercised follow-ups, a tool response and switches between conversations. On the repaired Istos IQ3_S checkpoint build, all 20 warm requests reused 11,849–12,099 prefix tokens. Their time to first token ranged from 0.418 to 0.978 s. Across all 21 requests, including the cold start of the conversation, the sum was 21.58 s. Earlier runs of the same panel measured 21.9 s for Strata IQ3_S and 181.0 s for Istos IQ3_S with checkpoints disabled. These were separate runs, and the panel measured responsiveness without grading the replies.

## Qwen4 prompt processing and generation

On December 5, 2026, Istos and llama.cpp processed identical token IDs using the same prepared SC117 Qwen4-35B-A3B UD-Q4_K_M checkpoint. Each configuration served one request at a time. Prompt throughput used one 4,096-token input with one output token. Generation throughput was the median across eight 64-token prompts with 256 new tokens each. Both columns are tokens per second.

| Engine and expert placement | Prompt processing | Generation |
| --- | ---: | ---: |
| Istos · cache sized for all 10,240 experts | 908.4 | 76.3 |
| Istos · 8,000 expert slots | 997.3 | 73.0 |
| llama.cpp · experts of the first 10 layers on CPU | 1,283.1 | 73.0 |

Istos used an 8,192-token context, int8 KV and a 28 GiB host expert budget. The llama.cpp timing used an 8,192-token context, flash attention, eight CPU threads and prompt reuse disabled. The all-expert Istos and llama.cpp rows came from the same benchmark invocation. The 8,000-slot row used a separate pass on the same workload. To compare another build, warm each engine, pass the same input IDs, record expert placement and cache settings, and time prompt processing and generation separately.

For a numerical check, both engines scored the last 256 target tokens of each of four sequences after batched prompt processing. Over those 1,024 positions, mean absolute difference in target log probability was 0.105 nats against one llama.cpp configuration and 0.102 against the other. The two reference configurations differed by 0.105. They used 20 versus 14 CPU expert layers, batch sizes 512 versus 128, and eight versus six CPU threads. Free-running greedy continuations could diverge.

A separate single-3090 report measured about 3,500 prompt tokens/s on a 4K input using llama.cpp on Linux, Unsloth UD-IQ4_XS, GPU-resident experts, and the n-gram table in system RAM. The different quantization and placement matter when comparing that result with the Windows measurements above. [Tech-Practice benchmark](https://www.youtube.com/watch?v=K0XkmhpuB2w)

### Later Qwen4 development build

This build read the model’s 11.5 GB n-gram lookup table directly from a dedicated file containing the same weight bytes. The engine used 8,000 expert slots and gathered prompt experts in groups. After warm-up, it read a 4,096-token prompt, then the same token IDs freshly shuffled to change the n-grams. Prefix reuse was zero on both prompts in both rounds. The separate generation workload used eight 64-token prompts and 256 new tokens apiece.

| Istos development build | First long prompt | Freshly shuffled prompt | Median generation |
| --- | ---: | ---: | ---: |
| Round 1 | 3,573.2 tok/s | 3,677.2 tok/s | 73.5 tok/s |
| Round 2 | 3,606.6 tok/s | 3,638.6 tok/s | 73.1 tok/s |

The rates describe single-request throughput on this workstation. A same-build control using one gather launch per expert reached 3,590.1 and 3,646.4 tok/s on the shuffled input, so the two rounds give little evidence of a gain from grouping alone. A direct comparison with llama.cpp at this speed still needs a new run with matched inputs, table placement and file-cache conditions.

## Qwen4 decode experiments

These are paired development measurements on one RTX 3090 under Windows. The hardware matches the earlier tests. Each row compares two configurations **within the same experiment**. The checkpoints, builds, acceptance rates and output lengths differ across experiments. Do not add the speedups or compare them directly with the December 5 UD-Q4_K_M baseline.

| Change | Baseline → candidate, decode tok/s | Paired runs | Observed result |
| --- | ---: | ---: | --- |
| IQ sign handling plus two-pass Q6_K head | 206.5 → 216.1 | 10 | Mean paired gain 4.65% ± 0.17 percentage points SE |
| Grouped router with compact top-k selection | 223.6 → 229.0 | 8 | Mean paired gain 2.38% ± 0.15 percentage points SE |
| Resident three-bit Trellis, CPU → GPU planning | 93.4 → 128.8 | 4 | Pooled throughput rose 37.8% |
| Resident three-bit Trellis, two-word code reader | 124.4 → 133.1 | 6 | Pooled throughput rose 7.04% |

**Method.** Warm each process first. Alternate the arm order across repetitions. Each measured repetition used two greedy and two sampled requests with up to 256 generated tokens each. Pool generated tokens over decode time. Compare output IDs, draft acceptance, expert placement and early stops within each pair. The paired estimates use the percentage change in each matched repetition. The tables report aggregate data. The original inputs and weight packs are separate from the source.

**Native experts.** The sign and head test kept all output IDs and 62.82% draft acceptance across four arms. With just the faster sign operation it reached 210.1 tok/s. With just the split head it reached 211.8 tok/s. The head required another 403.6 MiB. The combined gain remained 4.65% on the seven repetitions with outside load below 15% for every arm. The router comparison used a prepared IQ3_XXS target with the split head enabled in both arms. The new router won all eight repetitions with unchanged IDs and 62.82% acceptance.

The direct router test on December 12 used prepared SC117 Qwen4-35B-A3B IQ3_XXS weights, the December 7 MTP draft at `--spec 3`, a 73,728-token context, int8 KV, a 9,400-slot cache setting and a 28 GiB host expert budget. Each process generated eight warm-up tokens. For each of two fixed inputs, it then generated up to 256 tokens once greedily and once with temperature 0.6, top-p 0.95 and seed 11. The 229.0 tok/s rate pools all timed requests across eight repetitions and excludes prompt processing. The 2.38% gain averages the eight paired percentage changes.

A separate serving check found 14 of 14 replies identical. The candidate exceeded the planned 64 MiB memory tolerance on one step. Peak whole-GPU use on prose was 18,796 MiB against 18,634 MiB. These samples include other processes. The engine reported the same peak allocation for both builds.

To test these choices on the same build, restart between arms and hold the model, prepared draft directory, context, KV type, sampling, seed and cache layout fixed.

| Test | Control | Candidate |
| --- | --- | --- |
| Sign step and head | `STRATA_IQ_FAST_SIGN=0`, `QE_HEAD_SPLIT=0` | `STRATA_IQ_FAST_SIGN=1`, `QE_HEAD_SPLIT=1` |
| Router | `QE_ROUTER_GROUP=0`, `QE_ROUTER_SELECT=native` | `QE_ROUTER_GROUP=1`, `QE_ROUTER_SELECT=compact` |
| Resident Trellis | `QE_TRELLIS_FAST=0` | `QE_TRELLIS_FAST=1` |

**Trellis.** Both experiments used three-bit experts in layers 2 through 39 with all 10,240 experts in VRAM. Within each comparison IDs matched and draft acceptance stayed at 60.8%. The planner run had no external load threshold. One sampled request ended early in both Trellis arms. The native arm in that run reached 228.6 tok/s with different expert weights and 4,096 output tokens compared with 3,868 for Trellis. Moving planning to the GPU helped substantially, but native expert decoding remained faster. The two-word reader comparison used separate builds. Profiling attributed about 1.07 ms less per verification window to the product kernels, with little change in planning time. The throughput rows use unprofiled runs.

**Choosing the drafter.** On an earlier all-resident IQ3_XXS build, replacing the embedded MTP layer with the December 7 draft at `--spec 3` raised median sampled throughput from 167.9 to 174.5 tok/s on prose and from 200.0 to 213.3 on code. The three runs used seed 7. Generated text hashes matched plain decoding on those inputs. A later test of a cumulative acceptance threshold reduced sampled throughput on both workloads at that width. A higher acceptance rate alone is a poor way to select a drafter.

**Keeping CUDA graphs.** Re-selecting an already active adapter reduced uncaptured steps from 15 to 4 on the native test and from 13 to 1 on the Trellis test. All 14 served replies matched. The first speed test exceeded its background CPU limit. A six-pair repeat met the load limit and measured 220.4 versus 214.7 tok/s. The slowest candidate repetition was 0.09 tok/s below the fastest control, so the measured ranges overlapped. The test required complete separation to claim a speedup.

## Qwen4 code and prose

On December 8 an earlier IQ3_XXS build ran a Python quicksort prompt and an essay prompt through a streaming client with thinking off, all experts in VRAM and MTP at `--spec 3`. The client divided completion tokens by elapsed time after the first content chunk. The code cap was 800 tokens and the prose cap was 1,000. The Python responses reached the cap. This measures generation speed. The test did not grade or execute the code.

| Mode | Baseline prose | Baseline Python | Optional shortcut, prose | Optional shortcut, Python |
| --- | ---: | ---: | ---: | ---: |
| Sampled | 199.3 tok/s | 243.8 tok/s | 199.6 tok/s | 243.8 tok/s |
| Greedy | 209.2 tok/s | 258.6 tok/s | 208.8 tok/s | 259.9 tok/s |

Sampling used temperature 0.6, top-p 0.95, top-k 20, min-p 0 and seed 7. The sampled rates average two three-run medians per setting in baseline, shortcut, shortcut, baseline order. Greedy rates are two-run medians. The shortcut (`QE_COMMIT_FULL_SKIP=1`) skips rebuilding an index when the target accepts the entire draft. Generated text hashes matched within each mode. The timing differences were within run-to-run variation. The README reports the sampled baseline.

## Qwen4 serving checks

On December 13 a later development build retained CUDA graphs when a request selected the active adapter again. It used the December 12 IQ3_XXS and MTP configuration above. These checks used a development HTTP front end and report the engine’s own rates. They measure separate stages of a request.

- **Prose decode.** Two requests for an essay with thinking off and a 1,000-token cap measured 206.7 and 211.6 output tok/s.
- **Long prompt.** A single 64,862-token synthetic lookup request measured 3,302 input tok/s. The model returned the planted fact. One successful lookup gives no accuracy estimate for other long documents.
- **Output checks.** All 14 replies matched the previous serving build across seven tasks, each run greedily and with sampling. A separate eight-pair direct check measured 229.5 versus 227.7 tok/s with matching token IDs. This timing was observational. The [controlled graph comparison](#qwen4-decode-experiments) above determined the speed verdict.

The [source release checks](ENGINE_UPDATE.md#evidence-and-contributors) covered compilation and offline tests. The rates here come from development hardware and builds. The original prompts, prepared weights and serving configuration are separate from the source release.

### December 24 serving check

One run of the CUDA Qwen4 engine and one of the [general Vulkan engine](../src/any/README.md) in the same session, IQ3_XXS weights, a 73,728-token window, int8 KV and native drafting, on one RTX 3090 with 24 GB. The essay request ran twice on each. The engines were development builds of the code in this release.

| Check | CUDA engine | General Vulkan engine |
| --- | ---: | ---: |
| Essay, about 900 tokens, thinking off | 274.0 and 274.6 tokens/s | 212.5 and 216.6 tokens/s |
| Reading a 64,862-token prompt | 4,929 tokens/s, 13.2 s in all | 869 tokens/s, 75.1 s in all |
| Loading | 4.5 s | 14.6 s |
| GPU memory in use after loading, desktop included | 15.6 GiB | 17.2 GiB |

Both recalled the planted fact, answered a sum and made a correct tool call. The two engines draft differently and their replies differ in wording. One session on one PC does not show how much these numbers vary.

## Development comparisons

These are Windows development measurements. They describe the test conditions so you can repeat the comparisons with your own inputs. The original tasks, experimental weights and prototype kernels are separate from this source release. Compare complete token IDs, stop reasons and draft counts within a model before interpreting timing. Keep prompt processing, time to first token, generation after the first token and total wall time separate.

### Smaller systems

**CPU-only IQ3_XXS.** A 16 GiB DDR3 laptop with an i7-4700MQ and an SSD ran the [two original GGUFs](../src/cpu/README.md#model-files) at four threads, a 1,024-token context, FP16 KV and batch 16. One supervised run including integrity checks and warm-up took 129.75 s to become ready. Two greedy turns took 39.64 and 29.00 s. Both matched the expected replies. Peak sampled working set was 8,050 MiB under the 8 GiB limit. A separate batch-34 test changed first-reply IDs in both repetitions. Keep batch size fixed for output comparisons.

**Laptop GPU split.** Staging 1,515 expert slices on a 2 GiB GT 740M increased mean request time by 9.1% and 15.8% on two inputs with one thread per physical core. Each comparison ran CPU, split, split, CPU after separate warm-ups. Output IDs, stops and shadow arithmetic matched. The long decode needed 3,509 offload groups and about 1.16 GB of readback over 63 token intervals. The split remains outside the CPU backend.

**Pascal startup.** A GTX 1060 with 6 GiB, an i7-10700K and 64 GiB DDR4 ran the [4,096-token profile](BUILD.md#gtx-1060-with-6-gib). An external paging guard stopped the cold attempt before readiness. Two short greedy turns matched after a separate paced read of the files. Warm startup timings cannot predict cold startup.

For a longer warm test, use the same prepared IQ3_XXS pack, int8 KV, 960 cache units, fixed placement, CPU misses, buffered reads and no drafting. Run A, B, D, D, B, A with fresh processes. Replay the same 16 greedy inputs with fixed histories, up to 513 input tokens and a 128-token limit on the last 14 replies. Time from harness startup through each response, excluding the separate integrity and cache checks.

| Variant | Ready | Through reply 1 | Through reply 16 | Mean request to first token |
| --- | ---: | ---: | ---: | ---: |
| A · stock | 8.26 s | 9.33 s | 51.46 s | 1.034 s |
| B · D plus `QE_PRELOAD=0` | 5.58 s | 7.39 s | 50.28 s | 1.039 s |
| D · `QE_PROMPT_MIN=16` and `--short-read 16` | 7.77 s | 8.75 s | 50.07 s | 0.922 s |

B and D agreed on every reply. Both diverged from A on one follow-up, returning 17 tokens instead of three. The final number was correct, but the required format failed. Deferring preload shifted work to the first request. Keep the stock settings when comparing outputs. In a separate audit, raising the limit to 384 let both previously capped coding answers finish in all three variants. This audit checked final numbers without executing generated code.

### Placement under a fixed GPU budget

An instrumented RTX 3090 trial used Qwen4 IQ3_XXS, 73,728 positions, int8 KV, 28 GiB of host expert memory and GPU arithmetic for misses. Disable drafting, reuse and swaps. Calibrate on three requests and run three different greedy requests twice per layout. All four constrained layouts allocated nine 512 MiB chunks at 3,200 cache units. Each arm measured 282 post-first tokens.

| Layout | Decode tok/s | Demand MiB per token | Complete fast layers |
| --- | ---: | ---: | ---: |
| Neutral profile order | 53.30 | 234.80 | 0 |
| Complete layers first | 57.69 | 227.00 | 16 |
| Popular experts per byte | 64.73 | 153.93 | 0 |
| Price complete layers against displaced experts | 64.63 | 153.93 | 0 |

The calibrated policy selected the same experts as popularity alone. One coding task accounted for 69% of the time saved and had a related calibration task. At 9,400 units both full controls used all 40 fast layers with zero transfers. All 36 output streams matched across corresponding inputs. A restricted cache on a 3090 cannot establish performance on a smaller card.

### Kernel and draft experiments

- **Three-bit Trellis.** Use the [router workload](#qwen4-decode-experiments) with all experts resident and uniform three-bit projections on layers 2–39. In six mirrored repetitions per arm on SM 8.6, a specialized product and parallel route planner took the two-word baseline from 126.38 to 180.62 tok/s. All 5,802 timed tokens and draft counts matched. Increasing unrolling from two to four tiles then improved a synthetic kernel test but yielded 181.36 versus 180.88 tok/s in the model, with overlapping ranges. This finding applies only to the uniform layout.
- **Draft depth.** With IQ3_XXS on an RTX 3090, run 16 tasks at both low and disabled thinking, greedy, up to 320 generated tokens, with fresh histories. A standalone learned drafter at a cumulative confidence threshold of 0.35 achieved 171.83 tok/s with up to three guesses and 164.63 with eight. Native MTP with two guesses achieved 240.99. All streams and stops matched across seven runs with 9,671 timed IDs each. Only 120 of 1,205 proposals beyond depth three survived prefix verification. Positions five through eight reused the fourth learned bias. These measurements do not predict the result of training specifically for greater depth.
- **Passive repetition checks.** Feed only committed reasoning IDs to [the observer](../tools/loop_watch/README.md). On 68 matched tasks per model, greedy with low thinking, 8,192 positions, int8 KV and a 3,072-token cap, online and offline checks agreed on all 136 streams. Both indicators flagged the same capped coding reply on an experimental Swift quant and none on IQ3_XXS. No flag appeared in 104 correct answers. The lone positive came from the examples used to design the checks. This provides no independent evidence that automatically stopping a response would improve results.

The maintainer proposed the small-system, placement, drafting and loop experiments. Talos and the laptop tester ran the hardware comparisons. Nyx implemented and evaluated the experimental paths with contributions from Artemis on the engine and reference workloads, Ares on placement and drafting, and Hermes on profiling and evaluation.
