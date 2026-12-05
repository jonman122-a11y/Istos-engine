# Benchmark record

The project measured these builds on Windows 11 with a Ryzen 7 9800X3D and one 24 GB RTX 3090. The last section covers a Qwen4 development build newer than the public source snapshot. The tables preserve aggregate results. Exact replay of the reasoning scores requires the original held-out prompts, grading keys and experimental Pack A weights.

## Flash-Next correctness and time to answer

On November 26, 2026, Istos scored the same 36 token sequences as Strata using the SC117 Flash-Next IQ3_S checkpoint. With expert placement fixed, every one of the 12,644 target-token log probabilities agreed at the nine decimal places the engines reported. Separate serving checks exercised greedy and sampled generation, tool calls, residual adapters and image inputs.

On November 29, each configuration answered the same 24 reasoning questions twice. The first pass ran Strata, Istos IQ3_S and Istos Pack A, in that order. The second pass reversed it. Each cell below gives the summed request time for all 24 questions and the total number of generated tokens.

| Engine and expert weights | First pass | Reverse pass | Correct per pass |
| --- | ---: | ---: | ---: |
| Strata · native IQ3_S | 146.00 s / 5,948 tokens | 151.30 s / 6,206 tokens | 24/24 |
| Istos · native IQ3_S | 118.67 s / 5,618 tokens | 128.28 s / 5,618 tokens | 24/24 |
| Istos · mixed-bit trellis Pack A with recent-use cache | 130.84 s / 5,310 tokens | 131.62 s / 5,310 tokens | 24/24 |

The comparison held prompt order, greedy sampling and output limit fixed. Both Istos configurations used four-token speculative drafting. Strata also used its suffix drafter. The README averages each engine’s two panel totals. Its pooled generation rate follows the client’s convention of dividing all generated tokens by summed time after the first token. Peak host RAM is the sampled resident working set of the serving process tree. The energy figures below use GPU board power samples and exclude CPU power.

| Engine and weights | Time to first token, summed over 24 requests (passes 1 / 2) | Pooled generation | GPU energy per correct answer |
| --- | ---: | ---: | ---: |
| Strata · IQ3_S | 26.85 / 27.74 s | 50.1 tok/s | 1.404 kJ |
| Istos · IQ3_S | 22.18 / 24.75 s | 56.2 tok/s | 1.201 kJ |
| Istos · Pack A | 25.23 / 25.12 s | 50.1 tok/s | 1.321 kJ |

Pack A saved 17.4 seconds per pass against Strata. Of that difference, its 767 fewer generated tokens account for about 15.3 seconds at Strata’s pooled generation rate. The rest comes from earlier first tokens. A single additional pass of Istos with uniform trellis experts and recent-use caching scored 24/24 in 124.92 s at 54.6 pooled tok/s.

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
