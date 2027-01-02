# What changed in Istos Engine

## Windows Desktop Preview 3.10

[Windows ZIP, checksum and release notes](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.10)

- **Local Notes start on first send.** Open **Notes → Stop saving** before your first message to turn off saving for this chat and future chats. Other attached chats keep their own notes. Summaries and Code checkpoints are readable Markdown files in **Chat Notes**. Keep them private.
- **Check available memory per adapter.** Desktop lists the GPUs Vulkan detects, including busy cards and integrated graphics. The header distinguishes an Automatic comparison from the selected engine. This release uses the same inference binaries as 3.9.
- **Pick a drive for model downloads.** New files go into **Models** beside the application by default. With the model unloaded, use **Change folder** to choose a different drive. Existing files stay in place.
- **Select local model files.** Open **Advanced** to browse for the model, expert pack, lookup table and optional MTP folder. A failed drafter replacement now keeps a recovery copy if Windows blocks restoration.

## Windows Desktop Preview 3.9

[Windows ZIP, checksum and release notes](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.9)

- **Build a project in Code.** Connect a project folder and follow the model’s edits, checks and corrections in Activity. Command execution requires separate permission.
- **Trace a failure to a change.** Istos can pair a failing example with a recent edit, offer candidate locations for an ambiguous edit and ask for a fresh check after changes. Activity distinguishes passed checks from unfinished work.
- **Try a trained Qwen4 drafter.** The IQ3_XXS preset offers an optional helper that proposes tokens for Qwen4 to verify. Automatic times the available choices on your PC.
- **Keep one previous version.** After a successful managed update, Istos retains the previous working version and retires older managed copies.

## Windows Desktop Preview 3.8

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.8).

- **Built-in Qwen4 without an NVIDIA card**, on the processor or on AMD or Intel graphics. Istos times what the PC has once and keeps the fastest. Not tried on a PC with 16 GB or on a separate AMD or Intel card.
- **Two engines on NVIDIA cards.** With the drafter downloaded, Automatic keeps the one that finishes a reply sooner.
- **Web search without a key**, several chats at once, thinking levels, and words that show while they are written.

## Windows Desktop Preview 3.7

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.7). Extract the entire ZIP into a new folder and open **Istos.exe**. Models and settings from 3.6 stay where they are. The engine programs are the same as in 3.6.

- **Restart to update.** Istos looks for newer versions on GitHub twice a day, checks the download and offers a button. It can be turned off. Preview 3.6 and older cannot do this.
- **Faster Qwen4 on small NVIDIA cards.** An RTX 3070 with 8 GB went from 65 to about 86 tokens/s with the new starting settings. Its chat window grows from 4,096 to 32,768 tokens.
- **Find the best settings for this PC** times a few setups on cards that hold only a part of IQ3_XXS. It was tried on an RTX 3090 with most of its memory filled, not on a real small card.
- **A load that does not fit** tries again with less on the card.
- **Repairs.** Replies are laid out instead of showing Markdown signs, expired Windows certificates no longer block web search, and test sharing stays on once you turn it on.

## Windows Desktop Preview 3.6

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.6). Extract the entire ZIP into a new folder and open **Istos.exe**. Models and settings from 3.5 stay where they are.

- **Faster Qwen4 on smaller NVIDIA cards.** With IQ3_XXS and Automatic, the experts in use move to the card while Qwen writes. An RTX 3090 filled until an 8 GB card's free memory was left wrote 102 tokens/s instead of 57. No 8 or 12 GB card was tested. It does not apply with MTP files added.
- **System memory.** Below 6 GiB free, Istos gives memory back. This now also covers the general Vulkan engine's model file pages, and the new small-card setting.
- **More models load.** Gemma 3 27B stopped at the start in 3.5. A fault that could spoil GLM-4.7-Flash answers is repaired.
- **Long prompts on the general engine** are read more than twice as fast: 64,000 tokens in about 29 s, where 57,316 took 59.5 s in 3.5 (Qwen4 IQ3_XXS, RTX 3090). The CUDA engine is still faster.
- **Built-in Qwen4 on the general engine.** You can choose **Istos engine (any GPU)** by hand. Automatic does not choose it. It loads and reads long documents more slowly.
- **Drafting on that engine.** Get drafter downloads 1.6 GiB from Qwen's official release and makes a helper file on your PC. It guesses the next words and the model checks each one, so the words stay the model's own. An RTX 3090 went from 181 to 272 tokens/s, and from 46 to 59 when held to 8 GB. At the first load Istos tries both ways and keeps the faster one. No draft weights are included.
- `istos-any --cpu` computes without a graphics card. It is experimental and the app does not use it.

## Windows Desktop Preview 3.5

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.5). Extract the entire ZIP into a new folder and open **Istos.exe**. Models and settings from 3.4 stay where they are.

- **More models on any graphics card.** Model finder now runs GGUF files on Istos's [general Vulkan engine](../src/any/README.md), for NVIDIA, AMD and Intel graphics. It reads the tokenizer and chat template from the file and has an 8,192-token window. The CPU worker remains as a fallback.
- **Kernel settings.** On the first load of such a model Istos asks ten short questions on each engine that works and keeps the faster one. You can override the choice.
- **Folder tools.** On a built-in Qwen4 preset you can connect one folder. Qwen can then read and change its files. Writing can be switched off. Running commands is a separate switch that starts off. A file edit made with the tools can be undone. What a command did cannot.
- **Skills and answer check.** Short guides join your message when they fit the task. With tools on, Istos sends an answer back once if it claims a test, a change or a search that did not happen.
- **Chat Notes and Memory.** Chat Notes are off at first and save a readable summary beside the app. Memory is on at first and keeps facts in a file on this PC. You can read, delete or pause it.
- **Faster Qwen4.** All CUDA executables are rebuilt from this source. See the [serving check](BENCHMARKS.md#december-24-serving-check).

## December 24 source update

- `src/any` is a general engine that uses Vulkan only. `serve/istos_any` adds an OpenAI-style chat endpoint. [Build it](BUILD.md#general-vulkan-engine) without CUDA or llama.cpp.
- The CUDA engine has new kernels for hyper-connection mixing, routing and attention, optional 8-bit hyper-connection weights (`STRATA_HC_Q8`), a drafting depth that follows measured acceptance, table rows that are read ahead, and expert exchange between GPU and CPU during prompts and generation.
- An unmodified BF16 Qwen4 can run with its experts on the CPU.
- The CPU worker can prepare the next prompt while you are not typing. This option is experimental.

## Windows Desktop Preview 3.4

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.4). Extract the entire ZIP into a new folder and open **Istos.exe**. The [quick start](../README.md#get-started) covers in-app chat and optional tools.

- **Model finder** saves shortcuts to trusted local GGUF files and searches the public Hugging Face catalog on request. It estimates memory needs and prompt and generation speeds. Support is checked at load time.
- **Text chat** runs inside Istos. The [GGUF worker](../src/gguf/README.md) handles supported templates on CPU. Qwen3-8B Q6_K can also use [Direct Vulkan](../src/vulkan_direct/README.md). Both finder paths are text-only. Use a built-in Qwen4 preset for tools and the optional local API.
- **CPU and memory** updates include aligned prompt reuse, a pressure-sensitive free-RAM target and cooling feedback on supporting workers. [The IQ3_XXS backend guide](../src/cpu/README.md) covers the optional Vulkan worker and its limits. The standard CUDA 13 executables are unchanged from 3.3. The Pascal executable was rebuilt.
- **Privacy** controls keep file tools scoped to the current selection. Test sharing starts off. The ZIP contains no models. Read the [release notes](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.4) for verification details and hardware limits.

## Windows Desktop Preview 3.3

[Download the Windows ZIP and checksum](https://github.com/IstosEngine/Istos-engine/releases/tag/v0.1.0-preview.3.3). Extract everything into a new folder and launch **Istos.exe**. On the IQ3_XXS card, Automatic selects a modern CUDA, 6 GiB Pascal or AVX2 CPU engine. The card and `.\Istos.exe doctor --json | Out-String` in PowerShell use the same estimates. A hardware check cannot guarantee that a model fits.

Desktop includes per-tool controls and an optional local text API that shares the loaded model. Enable it after loading and use the displayed model ID and temporary key. Disabling the API revokes the key. The API and test sharing each start off. See [Get started](../README.md#get-started) for limits and setup.

## December 18 source update

- Run IQ3_XXS in a [Windows CPU console](../src/cpu/README.md) with AVX2, or build a separate [Pascal text backend](BUILD.md#gtx-1060-with-6-gib). The Desktop 3.2 archive is unchanged. See the [physical checks and limitations](BENCHMARKS.md#smaller-systems).
- Standalone scoring stops on reset, prompt, restoration or verification failure. Captures now keep only committed rows. Aggregate scores and top-k dumps are staged until processing and close succeed. Use distinct paths for `--out` and `--dump-file` in a fresh directory. Each file publishes separately, and earlier captures can survive a later error. Discard the entire run on nonzero exit.
- A competing expert read now returns the unused allocation to the correct size pool. A failed memory return prevents further allocation from that space. Reset and checkpoint restore clear pending verification state.
- `QE_WIN_FAST=0` disables both outer window graphs. For comparisons that isolate the fast path, set `QE_WIN_WHOLE=0` on **both** sides. Check the reported warm-ups, captures, launches, plain executions and failures by graph type and width. Per-layer graphs can still run.
- [Inspect image model headers](BUILD.md#image-model-inspection) offline or [observe exact reasoning loops](../tools/loop_watch/README.md) in a caller-supplied stream. The observer has no effect on generation.

The Windows release checks covered a standalone CPU build, a Qwen4 SM 6.1 build with CUDA 12.9, and Qwen4 and Flash-Next SM 8.6 builds with CUDA 13.0. All eight CPU CTest targets passed, including ten image CLI tests. Five native fixture checks lacked optional model files. No inference was run for publication.

The maintainer proposed expanding hardware support and comparing loop indicators passively. Nyx integrated the backends, observer and replay fixes, with review from Zeus and Hermes on replay. The inspector builds on Artemis’s image model work. See [development comparisons](BENCHMARKS.md#development-comparisons) for further measurements and credits.

## Qwen4

- Prepared IQ3_XXS packs can use grouped prompt processing when individual expert formats have no matrix-matrix kernel. For shared GGUF files, the loader maps the n-gram table directly. It can still read a separate table file.
- [Native multi-token prediction](../tools/mtp/README.md) uses the target model to verify proposals. Build the draft layer from a compatible GGUF or from the official December 7 BF16 tensors. The shortlist narrows only the draft head. Start with three verification rows and measure on your own prompts.
- The decode path groups Q8 projections, reuses CUDA graphs across repeated adapter selections, and combines routing and expert planning. A repeated selection of the active adapter avoids invalidating captured graphs. Switching adapters still requires rebuilding dependent state.
- The optional two-pass Q6_K output head uses score bounds to decide which rows require exact rescoring. It trades memory for fewer weight reads on eligible requests.
- A fully resident Trellis layer can group expert requests on the GPU. Its decoder reads a code window from two adjacent words. The loader also understands the int8-row format. The latter has synthetic and limited layer-level coverage.
- Qwen4 builds contain an optional DFlash2 verifier. Native MTP remains the starting point for the measured workloads. Use the [model guide](MODEL_AREAS.md) for constraints.

## Runtime and tests

The engine now reports its effective settings and flags options it ignores. It refuses to promise fixed expert placement when the configured backend can move experts. The working-set manager can release file-backed pages in response to RAM pressure.

On Windows the watchdog checks the driving thread, read activity and explicit scoring or protocol output. A blocked model can have a healthy diagnostics thread. The watchdog discounts reads by the input queue and the diagnostic pipe. The Windows process tests check exit 75 during journal writes, repeated input, split line endings, copied stderr and a blocked diagnostic stream. Separate checks keep workers alive during idle waits, file reads and explicit output. File journaling and stderr capture each require explicit opt-in.

A second regression sends a valid adapter request, a second request carrying an incompatible draft option, then a valid continuation. The serving loop rejects the incompatible request before backend dispatch, so it cannot change the adapter associated with a cached prefix. The CPU fixture checks call counts and protocol order. It does not exercise GPU cache contents.

## Additional tools

- [Vision](../tools/vision/README.md) includes a standalone CUDA encoder, a CPU preprocessing test and a small Python reference suite.
- [DeepSeek](MODEL_AREAS.md#deepseek-cpu-tools) includes offline inspection, CPU tensor checks and a text-router test. A separate Windows worker can handle generation if supplied by the operator. Native DeepSeek CUDA generation is still under development.

## Evidence and contributors

The earlier December 14 source release was built on Windows with MSVC 2022, CUDA 13.0 and architecture 86. Both Qwen executables and the standalone vision encoder compiled. The CPU tests cover process handling, routing and image preprocessing. The BF16 converter reproduced all four files of an existing December 7 draft runtime byte for byte. Release validation did not run GPU inference.

The [measurement notes](BENCHMARKS.md#qwen4-decode-experiments) separate the development experiments from release testing. Rebuild both Qwen variants when upgrading. The new sources do not install or start a model service.

Artemis integrated the engine and vision work. Ares contributed Qwen4 drafting, verification and kernel work, Hermes contributed router and output-head optimizations, and Zeus and Nyx reviewed replay, scheduling and correctness. The maintainer proposed trying the updated draft weights, a native vision encoder and a shared response to memory pressure. Nyx prepared this release and its public regression tests. The [project credits](../README.md#credits-and-license) and bundled notices cover the upstream components.
