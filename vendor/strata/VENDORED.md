# Vendored Strata routines

Istos uses source from [Strata](https://github.com/Niko1221/Strata), copyright © 2026 Niko1221 and the Strata contributors, under the [MIT license](LICENSE). The [file inventory](FILES.txt) and upstream origin comments identify the original imports. The copied ggml header retains the [llama.cpp MIT notice](third_party/ggml/LICENSE).

The original import came from a Strata-derived speed-v2 tree at `78c1fda0`. The two fused residual files came from the corresponding branch-layer revision `f9b88230`. These are identifiers in the source headers. Istos subsequently adapted portions for its own model geometries, routing and batched prompt paths.

The CPU library provides expert kernels and their dispatch. The CUDA libraries supply device and pinned-memory support, loaders, attention and expert kernels, quantization and prompt processing. Istos also uses Strata's suffix drafter and draft policy, including their tests. [CMakeLists.txt](CMakeLists.txt) records the sources, per-file switches and architecture constraints for the two model areas.

The build also compiles ggml from a separate [llama.cpp checkout at the pinned revision](https://github.com/ggml-org/llama.cpp/tree/3cf03257f219afbe7334045ff7c6a06ac68c627d). See the [build instructions](../../README.md).

Istos modifications in this update include grouped Q8 projections, paired BF16 operations, IQ sign and lookup handling, compact router selection, grouped expert planning and shared-expert launch reductions. The local changes retain the original file notices.
