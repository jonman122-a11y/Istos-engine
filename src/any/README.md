# General Vulkan engine

`istos-any` runs a GGUF model of a supported family on a Vulkan 1.1 GPU with subgroup arithmetic, from NVIDIA, AMD or Intel. It uses no llama.cpp library, GGML or CUDA. The other Istos engines are each built for one model and are faster on it. This one reads the network's structure from the file.

## Build and run

Use an x64 Visual Studio Developer Command Prompt with CMake, Ninja, Python 3.11 or newer and a Vulkan SDK.

```powershell
.\build-any.cmd
.\build-any\istos-any.exe --self-test
.\build-any\istos-any.exe --families
```

The self-test needs no model. It compares every matrix program with the processor. Run it first on a new card.

Start an OpenAI-style chat endpoint on this PC, with the tokenizer and chat template stored in the file:

```powershell
cd serve
python -m pip install jinja2 regex tokenizers jsonschema
python -m istos_any --model C:\Models\model.gguf --port 8141
```

Then send requests to `http://127.0.0.1:8141/v1/chat/completions`. It answers one request at a time. Requests that come from a web page are refused. Add `--gpu 1` for a second card and `--max-context N` for a shorter or longer window (65,536 tokens unless given).

## What it supports

- **Families:** Llama and Mistral, Qwen2, Qwen3, Qwen3 MoE, Qwen3.5, Qwen4, Gemma 3, Command R, Cohere 2, InternLM2, DeepSeek2 with compressed attention (GLM-4.7-Flash) and Nemotron-H. A file of another family is refused with a reason.
- **Weight formats:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, IQ1_S to IQ3_S, IQ4_NL and IQ4_XS.
- **Memory:** context and working memory go on the card first, then the layers in order. What does not fit stays in system memory, where the card reads it slowly over the bus.
- **Tools and thinking:** the server reads tool calls in the common dialects and separates reasoning from the answer.
- **Not supported:** several requests at once, and position scaling other than linear.

## What was measured

One RTX 3090 with 24 GB, Windows 11, December 2026.

| Model | Generation, tokens/s | Reading 2,048 tokens |
| --- | ---: | ---: |
| Qwen4-35B-A3B IQ3_XXS | 181 | about 0.80 s |
| The same with its draft layer, up to three guesses | 255 everyday questions, 354 code | |
| Qwen3-8B Q6_K | 61 | 2.4 s |

With the card held to less memory, so that experts lie in system memory, the draft layer took everyday replies from 45 to 57 tokens/s (6 GB), 51 to 66 (8 GB), 69 to 86 (12 GB) and 125 to 144 (16 GB), and code further. No card of those sizes was tested.

The CUDA Qwen4 engine is still ahead on the same card: 277 tokens/s on the everyday questions with drafts. It read a 64,862-token document in 13 s. This engine took 29 s for 64,000 tokens.

On 1,022 places in a text, the first choice matched llama.cpp's at 97.6% to 99.9% of places for Qwen3, Qwen3 MoE, Mistral, Qwen3.5, Nemotron-H, Gemma 3 and GLM-4.7-Flash. Qwen2, InternLM2, Command R and Cohere 2 were checked with small random models only or not yet. Small random models also ran correctly on an AMD integrated GPU. No Intel GPU has been tested.

## Files

| File | Holds |
| --- | --- |
| `gguf.hpp`, `grids.h` | The file reader and the decoding of every weight format |
| `model.hpp` | The network from the file's metadata, memory planning and the order of the work |
| `mul*.comp`, `weights.glsl` | Matrix products for different cards and batch sizes |
| `ops.comp`, `attend.comp`, `recur.comp` | Everything else a layer does |
| `kept.hpp` | Command stretches that are recorded once and replayed |
| `draft.hpp`, `draft.comp` | Qwen4's draft layer |
| `half.hpp` | Half precision for a few words at once |
| `../../tools/any/draft_file.py` | Makes the draft file from the 28 matrices of Qwen's official release |
| `picture.cpp`, `picture.comp` | Qwen4's picture encoder |
| `../../serve/istos_any` | Tokenizer, chat template, tool calls and the endpoint |
| `../../tools/any/variant.py` | Compiles changed shaders to compare them with the built-in ones in one load |

The codebooks in `grids.h` are part of the GGUF format definitions and come from ggml under the MIT license.
