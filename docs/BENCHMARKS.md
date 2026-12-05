# Benchmark record

The project measured these development builds on Windows 11 with a Ryzen 7 9800X3D and one 24 GB RTX 3090, before the first public snapshot. The tables preserve aggregate results. Exact replay of the reasoning scores requires the original held-out prompts, grading keys and experimental Pack A weights.

## Flash-Next correctness and time to answer

On November 26, 2026, Istos scored the same 36 token sequences as Strata using the SC117 Flash-Next IQ3_S checkpoint. With expert placement fixed, every one of the 12,644 target-token log probabilities agreed at the nine decimal places the engines reported. Separate serving checks exercised greedy and sampled generation, tool calls, residual adapters and image inputs.

On November 29, each configuration answered the same 24 reasoning questions twice. The first pass ran Strata, Istos IQ3_S and Istos Pack A, in that order. The second pass reversed it. Each cell below gives the summed request time for all 24 questions and the total number of generated tokens.

| Engine and expert weights | First pass | Reverse pass | Correct per pass |
| --- | ---: | ---: | ---: |
| Strata · native IQ3_S | 146.00 s / 5,948 tokens | 151.30 s / 6,206 tokens | 24/24 |
| Istos · native IQ3_S | 118.67 s / 5,618 tokens | 128.28 s / 5,618 tokens | 24/24 |
| Istos · mixed-bit trellis Pack A with recent-use cache | 130.84 s / 5,310 tokens | 131.62 s / 5,310 tokens | 24/24 |

Pack A and Strata both averaged about 50 generated tokens/s after the first token. Pack A finished sooner on this panel because it reached the first token sooner and generated shorter replies. On a separate seven-question reasoning panel capped at 6,144 generated tokens per attempt, native IQ3_S submitted one correct final answer and Pack A submitted zero. Thirteen of the fourteen attempts hit the cap with no visible answer.

## Qwen4 prompt processing and generation

On December 5, 2026, Istos and llama.cpp processed identical token IDs using the same prepared SC117 Qwen4-35B-A3B UD-Q4_K_M checkpoint. Each configuration served one request at a time. Prompt throughput used one 4,096-token input with one output token. Generation throughput was the median across eight 64-token prompts with 256 new tokens each. Both columns are tokens per second.

| Engine and expert placement | Prompt processing | Generation |
| --- | ---: | ---: |
| Istos · cache sized for all 10,240 experts | 908.4 | 76.3 |
| Istos · 8,000 expert slots | 997.3 | 73.0 |
| llama.cpp · experts of the first 10 layers on CPU | 1,283.1 | 73.0 |

Istos used an 8,192-token context, int8 KV and a 28 GiB host expert budget. The llama.cpp timing used an 8,192-token context, flash attention, eight CPU threads and prompt reuse disabled. To compare another build, warm each engine, pass the same input IDs, record expert placement and cache settings, and time prompt processing and generation separately.

For a numerical check, both engines scored the last 256 target tokens of each of four sequences after batched prompt processing. Over those 1,024 positions, mean absolute difference in target log probability was 0.105 nats against one llama.cpp configuration and 0.102 against the other. The two reference configurations differed by 0.105. They used 20 versus 14 CPU expert layers, batch sizes 512 versus 128, and eight versus six CPU threads. Free-running greedy continuations could diverge.

A separate single-3090 report measured about 3,500 prompt tokens/s on a 4K input using llama.cpp on Linux, Unsloth UD-IQ4_XS, GPU-resident experts, and the n-gram table in system RAM. The different quantization and placement matter when comparing that result with the Windows measurements above. [Tech-Practice benchmark](https://www.youtube.com/watch?v=K0XkmhpuB2w)
