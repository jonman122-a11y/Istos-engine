# Vendored Strata routine library (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
# Source: speed-v2 tree 78c1fda0. File list and omissions: VENDORED.md.
#
# Compile flags mirror Strata's own build of that tree (strata-train-build: STRATA_PORTABLE=ON, CUDA 13.0, sm_86)
# file by file, because the M1 gate is bitwise parity: the same defines, the same per-file --use_fast_math, the
# same /arch per CPU kernel file, and ggml-cpu built for the AVX2 portable baseline (the single-token CPU expert dots
# are ggml's, so ggml's ISA choice is part of the arithmetic).
#
# Targets:
#   qe_strata_cpu   CPU expert kernels + pool on ggml-cpu (no CUDA needed)
#   qe_strata_cuda  GPU runtime, pack/GGUF loaders, decode and prompt kernels, PLE reader   (QE_CUDA=ON)
#   qe_strata_mmq   llama.cpp MMQ instances for the prompt experts, from the ggml checkout (QE_CUDA=ON)

set(QE_GGML_DIR "${CMAKE_SOURCE_DIR}/../llama.cpp" CACHE PATH
    "llama.cpp checkout at 3cf03257 (the commit Strata's build pins; it carries Q2_0, type 42)")
set(QE_GGML_COMMIT "3cf03257f219afbe7334045ff7c6a06ac68c627d")
if(NOT EXISTS "${QE_GGML_DIR}/ggml/CMakeLists.txt")
  message(FATAL_ERROR "QE_GGML_DIR='${QE_GGML_DIR}' is not a llama.cpp checkout")
endif()
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${QE_GGML_DIR}" rev-parse HEAD
                  OUTPUT_VARIABLE _qe_ggml_head OUTPUT_STRIP_TRAILING_WHITESPACE
                  RESULT_VARIABLE _qe_git_result ERROR_VARIABLE _qe_git_error)
  if(NOT _qe_git_result STREQUAL "0")
    message(FATAL_ERROR "Cannot verify QE_GGML_DIR revision (${_qe_git_result}) ${_qe_git_error}")
  endif()
  if(NOT _qe_ggml_head STREQUAL QE_GGML_COMMIT)
    message(FATAL_ERROR "QE_GGML_DIR is at '${_qe_ggml_head}', expected ${QE_GGML_COMMIT} (Strata's pinned commit)")
  endif()
endif()

set(_qe_vs ${CMAKE_CURRENT_SOURCE_DIR})
set(_qe_strata_defs STRATA_Q6K_EXPERTS=1 STRATA_VERSION="0.1.44.1")
# Model areas (qwen-engine, docs/MODEL_AREAS.md): the Qwen4 area's experts are K-quants (UD-Q4_K_M), so its prompt
# products need the K-quant MMQ cases (on by default there: moe_mmq.cu kq_ok) and their ggml template instances.
if(QE_MODEL STREQUAL "QWEN4_35B")
  list(APPEND _qe_strata_defs STRATA_MMQ_KQUANTS=1)
endif()

# ---- ggml (static, CPU only; Strata's STRATA_PORTABLE settings) ----
enable_language(C)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
  set(${_f} ON CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${QE_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)

# ---- CPU expert kernels and pool ----
find_package(Threads REQUIRED)
add_library(qe_strata_cpu STATIC
  ${_qe_vs}/src/kernels/cpu/expert.cpp ${_qe_vs}/src/kernels/cpu/pool.cpp ${_qe_vs}/src/kernels/cpu/expert_layout.cpp
  ${_qe_vs}/src/kernels/cpu/q2_avx2.cpp ${_qe_vs}/src/kernels/cpu/native_expert.cpp ${_qe_vs}/src/kernels/cpu/iq_avx512.cpp
  ${_qe_vs}/src/kernels/cpu/iq_avx2.cpp
  # run-time dispatch rungs referenced by native_expert.cpp / expert_layout.cpp (needed to link; not taken on AVX-512)
  ${_qe_vs}/src/kernels/cpu/iq_avx1.cpp ${_qe_vs}/src/kernels/cpu/q2_avx1.cpp ${_qe_vs}/src/kernels/cpu/kq_avx2.cpp
  ${_qe_vs}/src/kernels/cpu/nvfp4_avx2.cpp ${_qe_vs}/src/kernels/cpu/nvfp4_avx512.cpp)
target_include_directories(qe_strata_cpu PUBLIC ${_qe_vs}/include PRIVATE ${_qe_vs}/third_party/ggml)
target_compile_definitions(qe_strata_cpu PUBLIC STRATA_NATIVE_EXPERTS=1 PRIVATE ${_qe_strata_defs})
target_link_libraries(qe_strata_cpu PUBLIC ggml-cpu ggml-base Threads::Threads)
if(MSVC)
  set_source_files_properties(${_qe_vs}/src/kernels/cpu/expert.cpp ${_qe_vs}/src/kernels/cpu/iq_avx512.cpp
                              ${_qe_vs}/src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(${_qe_vs}/src/kernels/cpu/kq_avx2.cpp ${_qe_vs}/src/kernels/cpu/nvfp4_avx2.cpp
                              PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(${_qe_vs}/src/kernels/cpu/q2_avx1.cpp ${_qe_vs}/src/kernels/cpu/iq_avx1.cpp
                              PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(${_qe_vs}/src/kernels/cpu/q2_avx2.cpp ${_qe_vs}/src/kernels/cpu/iq_avx2.cpp
                              PROPERTIES COMPILE_OPTIONS "/arch:AVX2" COMPILE_DEFINITIONS "STRATA_AVXVNNI=1")
  target_compile_options(qe_strata_cpu PRIVATE /W0 /utf-8)
else()
  message(FATAL_ERROR "qe_strata_cpu: only the MSVC build is set up (the reference PC); add GCC/Clang flags first")
endif()

# ---- drafting: the prompt-lookup (suffix) drafter and the per-round draft policy (plain C++, no special flags) ----
add_library(qe_strata_spec STATIC ${_qe_vs}/src/spec/suffix_drafter.cpp ${_qe_vs}/src/spec/draft_policy.cpp)
target_include_directories(qe_strata_spec PUBLIC ${_qe_vs}/include)
if(MSVC)
  target_compile_options(qe_strata_spec PRIVATE /W0 /utf-8)
endif()
if(QE_TESTS)
  # Strata's own unit tests of those two files, unmodified
  add_executable(qe_strata_suffix_drafter_test ${_qe_vs}/src/spec/suffix_drafter_test.cpp)
  target_link_libraries(qe_strata_suffix_drafter_test PRIVATE qe_strata_spec)
  add_executable(qe_strata_draft_policy_test ${_qe_vs}/src/spec/draft_policy_test.cpp)
  target_link_libraries(qe_strata_draft_policy_test PRIVATE qe_strata_spec)
  if(MSVC)
    target_compile_options(qe_strata_suffix_drafter_test PRIVATE /W0 /utf-8)
    target_compile_options(qe_strata_draft_policy_test PRIVATE /W0 /utf-8)
  endif()
endif()

if(NOT QE_CUDA)
  return()
endif()

# ---- GPU runtime, loaders, kernels ----
set(_qe_fast_math_files
  native_mmvq native_bf16 native_gr_norm native_moe native_gr_postops native_router native_qsa native_rope
  native_ple_postops native_qsa_indexer)
add_library(qe_strata_cuda STATIC
  ${_qe_vs}/src/core/device.cu ${_qe_vs}/src/core/pinned.cu ${_qe_vs}/src/core/weights.cpp ${_qe_vs}/src/core/layout.cpp
  ${_qe_vs}/src/core/native_dense.cpp ${_qe_vs}/src/core/native_head.cpp
  ${_qe_vs}/src/platform/memory.cpp ${_qe_vs}/src/platform/direct_file.cpp
  ${_qe_vs}/src/kernels/ngram.cpp ${_qe_vs}/src/ngram/ple_reader.cpp
  ${_qe_vs}/src/kernels/cuda/fused_gr.cu ${_qe_vs}/src/kernels/cuda/native_gr_norm.cu
  ${_qe_vs}/src/kernels/cuda/native_gr_postops.cu ${_qe_vs}/src/kernels/cuda/native_bf16.cu
  ${_qe_vs}/src/kernels/cuda/native_mmvq.cu ${_qe_vs}/src/kernels/cuda/verify_kernels.cu
  ${_qe_vs}/src/kernels/cuda/native_rope.cu ${_qe_vs}/src/kernels/cuda/native_qsa.cu
  ${_qe_vs}/src/kernels/cuda/native_qsa_indexer.cu ${_qe_vs}/src/kernels/cuda/qsa_select.cu
  ${_qe_vs}/src/kernels/cuda/qsa_decode_attn.cu ${_qe_vs}/src/kernels/cuda/kv_q8.cu ${_qe_vs}/src/kernels/cuda/qsa.cu
  ${_qe_vs}/src/kernels/cuda/ple.cu ${_qe_vs}/src/kernels/cuda/native_ple_postops.cu
  ${_qe_vs}/src/kernels/cuda/native_router.cu ${_qe_vs}/src/kernels/cuda/elementwise.cu
  ${_qe_vs}/src/kernels/cuda/iq_kernels.cu ${_qe_vs}/src/kernels/cuda/shared_expert.cu
  ${_qe_vs}/src/kernels/cuda/native_moe.cu ${_qe_vs}/src/kernels/cuda/s2_expert_grouped.cu
  ${_qe_vs}/src/kernels/cuda/sampler.cu ${_qe_vs}/src/kernels/cuda/quantize_act.cu ${_qe_vs}/src/kernels/cuda/cvec.cu
  ${_qe_vs}/src/kernels/cuda/rope.cu ${_qe_vs}/src/kernels/cuda/router_top10.cu
  ${_qe_vs}/src/kernels/cuda/gdn.cu ${_qe_vs}/src/kernels/cuda/qsa_prompt_attn.cu ${_qe_vs}/src/kernels/cuda/dequant_bf16.cu
  ${_qe_vs}/src/prefill/kernels.cu ${_qe_vs}/src/prefill/gemm.cu
  # fallback paths referenced by shared_expert.cu and ple.cu (needed to link)
  ${_qe_vs}/src/kernels/cuda/s2_gemv_q8.cu ${_qe_vs}/src/kernels/cuda/s_gemv.cu
  # gr_write / gr_write_multi: the residual write after a layer (verify.cpp calls them)
  ${_qe_vs}/src/kernels/cuda/gr.cu)
foreach(_f IN LISTS _qe_fast_math_files)
  set_source_files_properties(${_qe_vs}/src/kernels/cuda/${_f}.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
endforeach()
target_include_directories(qe_strata_cuda PUBLIC ${_qe_vs}/include ${CUDAToolkit_INCLUDE_DIRS}
                           PRIVATE ${_qe_vs}/third_party/ggml ${QE_GGML_DIR}/ggml/include)
target_compile_definitions(qe_strata_cuda PRIVATE ${_qe_strata_defs} STRATA_NATIVE_EXPERTS=1 STRATA_PREFILL_MMQ=1
                           STRATA_PREFILL_FUSED=1)
target_compile_options(qe_strata_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W0 /utf-8>
                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -w>)
target_link_libraries(qe_strata_cuda PUBLIC qe_strata_cpu CUDA::cudart CUDA::cublas CUDA::cublasLt)

# ---- llama.cpp MMQ instances for the pack's prompt-expert types (from the pinned checkout) ----
set(_qe_gg ${QE_GGML_DIR}/ggml)
# Strata's list: the pack's types plus iq2_xxs / iq2_xs, which moe_mmq.cu's type switch references
set(_qe_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
if(QE_MODEL STREQUAL "QWEN4_35B")
  list(APPEND _qe_mmq_types q4_k q5_k q6_k q5_1)
endif()
# moe_mmq.cu's switch also references the NVFP4 prompt kernels (w4a8; w4a4 built for the plain arch, as Strata does
# below sm_120)
set(_qe_mmq_sources ${_qe_vs}/src/prefill/moe_mmq.cu ${_qe_vs}/src/prefill/ggml_cuda_host.cu ${_qe_gg}/src/ggml-cuda/quantize.cu
    ${_qe_vs}/src/prefill/mmq_nvfp4_w4a8.cu ${_qe_vs}/src/prefill/mmq_nvfp4_w4a4.cu)
foreach(_t IN LISTS _qe_mmq_types)
  list(APPEND _qe_mmq_sources ${_qe_gg}/src/ggml-cuda/template-instances/mmq-instance-${_t}.cu)
endforeach()
add_library(qe_strata_mmq STATIC ${_qe_mmq_sources})
target_include_directories(qe_strata_mmq PRIVATE ${_qe_gg}/include ${_qe_gg}/src ${_qe_gg}/src/ggml-cuda
                           PUBLIC ${_qe_vs}/include)
target_compile_definitions(qe_strata_mmq PRIVATE ${_qe_strata_defs})
target_compile_options(qe_strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math -lineinfo -w
                       -Xcompiler=/bigobj>)
target_link_libraries(qe_strata_mmq PUBLIC ggml-base CUDA::cudart CUDA::cuda_driver)
target_link_libraries(qe_strata_cuda PUBLIC qe_strata_mmq)
