cmake_minimum_required(VERSION 3.26)
project(istos VERSION 0.0.1 LANGUAGES CXX)

# Istos Engine: our own engine for the Qwen3.8-Flash-Next family and Qwen4-35B-A3B (docs/MODEL_AREAS.md).
# The repository folder and the QE_* / qe:: names keep the earlier qwen-engine prefix.
# Toolchain on the reference PC: MSVC 2022 + CUDA 13.0 + Ninja (same as the Strata builds there).

option(QE_CUDA  "Build CUDA code (vendored routines, GPU paths)" OFF)
option(QE_TESTS "Build unit tests" ON)
set(QE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (sm_80/86 tier first)")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
# The vendored Strata routines are built exactly as Strata's portable release build: static MSVC runtime (-MT).
# Everything linked together must agree, so the whole project uses it.
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# Warnings for our own code only (an INTERFACE target), never global: vendored and ggml sources keep their flags.
add_library(qe_warnings INTERFACE)
if(MSVC)
  target_compile_options(qe_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /utf-8 /EHsc>)
else()
  target_compile_options(qe_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
endif()

if(QE_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${QE_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # Strata's release CUDA flags on the reference PC (strata-train-build), so the vendored kernels compile alike.
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "" FORCE)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# Model area (docs/MODEL_AREAS.md): FLASH_NEXT (default, istos.exe) or QWEN4_35B (istos-qwen4.exe). One
# build directory per area; the kernels fix the model shape at compile time.
set(QE_MODEL "FLASH_NEXT" CACHE STRING "Model area: FLASH_NEXT or QWEN4_35B")
set_property(CACHE QE_MODEL PROPERTY STRINGS FLASH_NEXT QWEN4_35B)
if(QE_MODEL STREQUAL "QWEN4_35B")
  add_compile_definitions(QE_MODEL_QWEN4_35B=1)
elseif(NOT QE_MODEL STREQUAL "FLASH_NEXT")
  message(FATAL_ERROR "QE_MODEL must be FLASH_NEXT or QWEN4_35B")
endif()

# Isolate the Pascal port. Do not silently remove features from a multi-arch build.
if(QE_CUDA AND QE_CUDA_ARCH STREQUAL "61-real")
  if(NOT QE_MODEL STREQUAL "QWEN4_35B" OR CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    message(FATAL_ERROR "SM 61 research build requires Qwen4 and a compatible pre-13 CUDA toolkit")
  endif()
  add_compile_definitions(QE_PASCAL=1 STRATA_EXPERIMENTAL_SM60=1)
endif()

# Vendored Strata routine library (CPU kernels always; CUDA parts with QE_CUDA).
add_subdirectory(vendor/strata)

option(ISTOS_DIRECT_VULKAN "Build the standalone Qwen3-8B Q6_K Vulkan engine" OFF)
if(ISTOS_DIRECT_VULKAN)
  add_subdirectory(src/vulkan_direct)
endif()

# Owned, CPU-side core: formats, traffic profiles, placement, tuning file, protocol parsing.
add_library(qe_core STATIC
  src/experts/formats.cpp
  src/experts/deepseek_router.cpp
  src/experts/ds41_route_bias.cpp
  src/experts/traffic_profile.cpp
  src/placement/static_plan.cpp
  src/placement/ranked_residency.cpp
  src/tuning/tuning_file.cpp
  src/engine/protocol.cpp
  src/engine/serve_loop.cpp
  src/engine/suffix_rounds.cpp
  src/engine/model_area.cpp
  src/engine/effective_settings.cpp
  src/engine/hang_watch.cpp
  src/engine/settings.cpp
  src/engine/journal.cpp
  src/engine/telemetry.cpp
  src/engine/ws_trim.cpp
  src/util/json.cpp
  src/hooks/capture.cpp
)
target_include_directories(qe_core PUBLIC src)
target_link_libraries(qe_core PUBLIC qe_strata_spec PRIVATE qe_warnings)

# Owned model side on the vendored CPU library: the Flash-Next family module (GGUF geometry, layer tensors) and the
# expert dispatch (CPU kernels bound per format).
add_library(qe_model STATIC
  src/model/flash_next.cpp
  src/model/trellis_pack.cpp
  src/experts/dispatch.cpp
  src/experts/float16_rows_avx2.cpp
  src/experts/trellis_cpu.cpp
  src/experts/trellis_cpu_avx512.cpp
)
target_link_libraries(qe_model PUBLIC qe_core qe_strata_cpu PRIVATE qe_warnings)
# the trellis CPU routine's AVX-512 body and the 16-bit float rows (run only after a CPU check; the rest of the build keeps its flags)
if(MSVC)
  set_source_files_properties(src/experts/trellis_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/experts/float16_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(src/experts/trellis_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512vl")
  set_source_files_properties(src/experts/float16_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()

add_executable(istos src/engine/main.cpp src/engine/deepseek_worker.cpp src/engine/deepseek_router_cmd.cpp)
if(WIN32)
  target_link_libraries(istos PRIVATE shell32)
endif()
if(QE_MODEL STREQUAL "QWEN4_35B")
  set_target_properties(istos PROPERTIES OUTPUT_NAME istos-qwen4)
endif()
target_link_libraries(istos PRIVATE qe_core qe_model qe_warnings)

# Safetensors headers are also used by the optional Qwen4 draft model.
add_library(qe_image STATIC src/areas/image/st_file.cpp src/areas/image/families.cpp)
target_include_directories(qe_image PUBLIC src)
target_link_libraries(qe_image PUBLIC qe_core PRIVATE qe_warnings)
add_executable(istos-image src/areas/image/image_main.cpp)
target_link_libraries(istos-image PRIVATE qe_image qe_warnings)

# Standalone CPU inspection, dequantization and T16 verification.
add_executable(istos-deepseek src/areas/deepseek41/ds41_main.cpp src/areas/deepseek41/ds41_config.cpp
               src/areas/deepseek41/ds41_weights.cpp src/areas/deepseek41/ds41_meta.cpp
               src/areas/deepseek41/ds41_dequant_cmd.cpp src/areas/deepseek41/ds41_t16_cmd.cpp)
target_include_directories(istos-deepseek PRIVATE src)
target_link_libraries(istos-deepseek PRIVATE qe_strata_spec ggml-base qe_warnings)
if(QE_CUDA)
  # The GPU layer graph links against the vendored CUDA library.
  add_library(qe_gpu STATIC src/model/layer_replay.cpp src/model/mtp_draft.cpp src/engine/layer_replay_cmd.cpp src/engine/score_cmd.cpp
              src/engine/strata_residency.cpp
              src/engine/model_backend.cpp src/engine/trellis_check_cmd.cpp src/engine/float16_check_cmd.cpp src/model/trellis_expert.cu src/model/trellis_gemm.cu src/model/fp8_expert.cu src/model/float16_expert.cu src/model/device_plan.cu src/model/gr_fast.cu src/model/gr_q8.cu src/model/bf16_rows.cu src/model/attn_fast.cu src/model/qsa_tiles.cu
              src/nano/qnano.cpp src/nano/t3.cu src/engine/nano_t3_check_cmd.cpp src/nano/s3gen.cu src/engine/nano_s3gen_check_cmd.cpp src/engine/nano_speak_cmd.cpp)
  set_source_files_properties(src/model/trellis_expert.cu src/model/trellis_gemm.cu src/model/fp8_expert.cu src/model/float16_expert.cu src/model/device_plan.cu src/model/gr_fast.cu src/model/gr_q8.cu src/model/bf16_rows.cu src/model/attn_fast.cu src/model/qsa_tiles.cu src/nano/t3.cu src/nano/s3gen.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(qe_gpu PROPERTIES CUDA_ARCHITECTURES ${QE_CUDA_ARCH})
  # the split Q6_K head (Hermes E2): its exact scores must be the dense head's bits, so it builds with the vendored
  # kernels' float settings (--use_fast_math, as vendor/strata's CMakeLists sets for them)
  target_sources(qe_gpu PRIVATE src/model/head_split.cu)
  set_source_files_properties(src/model/head_split.cu PROPERTIES LANGUAGE CUDA COMPILE_OPTIONS "--use_fast_math")
  target_link_libraries(qe_gpu PUBLIC qe_model qe_strata_cuda PRIVATE qe_warnings)
  if(QE_MODEL STREQUAL "QWEN4_35B")
    target_sources(qe_gpu PRIVATE src/model/dflash2.cu)
    target_link_libraries(qe_gpu PRIVATE qe_image CUDA::cublas)
  endif()
  target_link_libraries(istos PRIVATE qe_gpu)
  target_compile_definitions(istos PRIVATE QE_HAVE_CUDA=1)
endif()

if(QE_TESTS)
  enable_testing()
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME image_inspect_cli COMMAND "${Python3_EXECUTABLE}" -I -B
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/test_image_cli.py" "$<TARGET_FILE:istos-image>")
    add_test(NAME deepseek_router_cli COMMAND "${Python3_EXECUTABLE}"
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/link/test_deepseek_router_cli.py" $<TARGET_FILE:istos>)
    if(WIN32)
      add_executable(qe_hang_watch_fixture tests/link/hang_watch_fixture.cpp)
      target_link_libraries(qe_hang_watch_fixture PRIVATE qe_core)
      add_test(NAME hang_watch_process COMMAND "${Python3_EXECUTABLE}"
               "${CMAKE_CURRENT_SOURCE_DIR}/tests/link/test_hang_watch.py" $<TARGET_FILE:qe_hang_watch_fixture>)
      set_tests_properties(hang_watch_process PROPERTIES TIMEOUT 30)
      add_executable(qe_deepseek_worker_fixture tests/link/deepseek_worker_fixture.cpp)
      if(MINGW)
        target_link_options(qe_deepseek_worker_fixture PRIVATE -municode)
      endif()
      add_test(NAME deepseek_worker COMMAND "${Python3_EXECUTABLE}"
               "${CMAKE_CURRENT_SOURCE_DIR}/tests/link/test_deepseek_worker.py"
               $<TARGET_FILE:istos> $<TARGET_FILE:qe_deepseek_worker_fixture>)
      set_tests_properties(deepseek_worker PROPERTIES TIMEOUT 45)
    endif()
  endif()
  if(QE_CUDA)
    if(QE_MODEL STREQUAL "QWEN4_35B")
      add_executable(qe_dflash2_fixture EXCLUDE_FROM_ALL tests/bench/dflash2_fixture.cpp)
      target_link_libraries(qe_dflash2_fixture PRIVATE qe_gpu CUDA::cudart)
    endif()
    add_executable(qe_head_rows EXCLUDE_FROM_ALL tests/bench/head_rows.cpp)
    target_link_libraries(qe_head_rows PRIVATE qe_strata_cuda qe_warnings CUDA::cudart)
    add_executable(qe_q8_producer_parity EXCLUDE_FROM_ALL tests/bench/q8_producer_parity.cu)
    set_target_properties(qe_q8_producer_parity PROPERTIES CUDA_ARCHITECTURES "${QE_CUDA_ARCH}")
    target_link_libraries(qe_q8_producer_parity PRIVATE qe_strata_cuda CUDA::cudart)
    add_executable(qe_q8_warp_parity EXCLUDE_FROM_ALL tests/bench/q8_warp_parity.cu)
    set_target_properties(qe_q8_warp_parity PROPERTIES CUDA_ARCHITECTURES "${QE_CUDA_ARCH}")
    target_link_libraries(qe_q8_warp_parity PRIVATE qe_strata_cuda CUDA::cudart)
  endif()
  add_executable(qe_unit_tests
    tests/unit/test_main.cpp
    tests/unit/test_formats.cpp
    tests/unit/test_traffic_profile.cpp
    tests/unit/test_static_plan.cpp
    tests/unit/test_tuning_file.cpp
    tests/unit/test_protocol.cpp
    tests/unit/test_capture.cpp
    tests/unit/test_checkpoint_layout.cpp
    tests/unit/test_checkpoint_policy.cpp
    tests/unit/test_native_group_plan.cpp
    tests/unit/test_image_rows.cpp
    tests/unit/test_ple_ahead.cpp
    tests/unit/test_trellis.cpp
    tests/unit/test_model_dispatch.cpp
    tests/unit/test_deepseek_router.cpp
    tests/unit/test_suffix_rounds.cpp
    tests/unit/test_hang_watch.cpp
    tests/unit/test_settings.cpp
    tests/unit/test_journal.cpp
    tests/unit/test_ws_trim.cpp
    tests/unit/test_ds41_route_bias.cpp
    tests/unit/test_image_area.cpp
    tests/unit/test_model_area.cpp
    tests/unit/test_effective_settings.cpp
    tests/unit/test_ranked_residency.cpp
    tests/unit/test_read_settings.cpp
    tests/unit/test_route_choice.cpp
    tests/unit/test_lookahead.cpp
    tests/unit/test_host_store.cpp
    tests/unit/test_host_publication.cpp
    tests/unit/test_score_recovery.cpp
    tests/unit/test_prompt_memory.cpp
    tests/unit/test_depth_policy.cpp
    tests/unit/test_expert_spill.cpp
    tests/unit/test_expert_use.cpp
    tests/unit/test_step_gates.cpp
    tests/unit/test_step_routing.cpp
    tests/unit/test_float16_rows.cpp
    tests/unit/test_depth_kv.cpp
    tests/unit/test_replay_settings.cpp
    tests/unit/test_replay_graph.cpp
  )
  target_link_libraries(qe_unit_tests PRIVATE qe_core qe_model qe_image qe_warnings)
  target_include_directories(qe_unit_tests PRIVATE tests/unit)
  # test_ple_ahead.cpp: the per-token table's reader has no GPU code but is part of the CUDA library, which these
  # tests do not link, so they build its files themselves
  set(_qe_ple_sources vendor/strata/src/kernels/ngram.cpp vendor/strata/src/ngram/ple_reader.cpp
                      vendor/strata/src/platform/memory.cpp vendor/strata/src/platform/direct_file.cpp)
  target_sources(qe_unit_tests PRIVATE ${_qe_ple_sources})
  if(MSVC)
    set_source_files_properties(${_qe_ple_sources} PROPERTIES COMPILE_OPTIONS "/W0")
  endif()
  add_test(NAME unit COMMAND qe_unit_tests)
  add_test(NAME strata_suffix_drafter COMMAND qe_strata_suffix_drafter_test)
  add_test(NAME strata_draft_policy COMMAND qe_strata_draft_policy_test)
endif()

# The picture encoder istos-vision.exe (tools/vision): opt-in and self-contained (CUDA runtime + cuBLAS, no engine
# libraries), so the default build and the istos target are unchanged. See tools/vision/README.md.
option(QE_VISION "Build istos-vision.exe (needs QE_CUDA) and its CPU preprocessing test" OFF)
if(QE_VISION)
  add_subdirectory(tools/vision)
endif()

# Link proof for the vendored subset: every object of each vendored library is forced in (/WHOLEARCHIVE).
if(MSVC)
  add_executable(qe_vendor_linkcheck_cpu tests/link/linkcheck.cpp)
  target_link_libraries(qe_vendor_linkcheck_cpu PRIVATE qe_strata_cpu)
  target_link_options(qe_vendor_linkcheck_cpu PRIVATE "/WHOLEARCHIVE:$<TARGET_FILE:qe_strata_cpu>"
                      "/MAP:$<TARGET_FILE_DIR:qe_strata_cpu>/qe_vendor_linkcheck_cpu.map")
  if(QE_CUDA)
    add_executable(qe_vendor_linkcheck tests/link/linkcheck.cpp)
    target_link_libraries(qe_vendor_linkcheck PRIVATE qe_strata_cuda)
    target_link_options(qe_vendor_linkcheck PRIVATE "/WHOLEARCHIVE:$<TARGET_FILE:qe_strata_cuda>"
                        "/WHOLEARCHIVE:$<TARGET_FILE:qe_strata_mmq>" "/WHOLEARCHIVE:$<TARGET_FILE:qe_strata_cpu>"
                        "/MAP:$<TARGET_FILE_DIR:qe_strata_cuda>/qe_vendor_linkcheck.map")
  endif()
endif()
