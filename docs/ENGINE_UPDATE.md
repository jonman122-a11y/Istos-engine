# What changed in Istos Engine

This update expands Qwen4 decoding and adds a standalone vision encoder, CPU model inspection tools and recovery tests. It includes source and synthetic fixtures. Bring your own compatible checkpoints, tokenizer, packs and profiles.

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

The release was built on Windows with MSVC 2022, CUDA 13.0 and architecture 86. Both Qwen executables and the standalone vision encoder compiled. The CPU tests cover process handling, routing and image preprocessing. The BF16 converter reproduced all four files of an existing December 7 draft runtime byte for byte. Release validation did not run GPU inference.

The [measurement notes](BENCHMARKS.md#qwen4-decode-experiments) separate the development experiments from release testing. Rebuild both Qwen variants when upgrading. The new sources do not install or start a model service.

Artemis integrated the engine and vision work. Ares contributed Qwen4 drafting, verification and kernel work, Hermes contributed router and output-head optimizations, and Zeus and Nyx reviewed replay, scheduling and correctness. The maintainer proposed trying the updated draft weights, a native vision encoder and a shared response to memory pressure. Nyx prepared this release and its public regression tests. The [project credits](../README.md#credits-and-license) and bundled notices cover the upstream components.
