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

# Vendored Strata routine library (CPU kernels always; CUDA parts with QE_CUDA).
add_subdirectory(vendor/strata)

# Owned, CPU-side core: formats, traffic profiles, placement, tuning file, protocol parsing.
add_library(qe_core STATIC
  src/experts/formats.cpp
  src/experts/traffic_profile.cpp
  src/placement/static_plan.cpp
  src/tuning/tuning_file.cpp
  src/engine/protocol.cpp
  src/engine/serve_loop.cpp
  src/engine/suffix_rounds.cpp
  src/engine/model_area.cpp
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
  src/experts/trellis_cpu.cpp
  src/experts/trellis_cpu_avx512.cpp
)
target_link_libraries(qe_model PUBLIC qe_core qe_strata_cpu PRIVATE qe_warnings)
# the trellis CPU routine's AVX-512 body (runs only after a CPU check; the rest of the build keeps its flags)
if(MSVC)
  set_source_files_properties(src/experts/trellis_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties(src/experts/trellis_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512vl")
endif()

add_executable(istos src/engine/main.cpp)
if(QE_MODEL STREQUAL "QWEN4_35B")
  set_target_properties(istos PROPERTIES OUTPUT_NAME istos-qwen4)
endif()
target_link_libraries(istos PRIVATE qe_core qe_model qe_warnings)
if(QE_CUDA)
  # The GPU layer graph links against the vendored CUDA library.
  add_library(qe_gpu STATIC src/model/layer_replay.cpp src/model/mtp_draft.cpp src/engine/layer_replay_cmd.cpp src/engine/score_cmd.cpp
              src/engine/model_backend.cpp src/engine/trellis_check_cmd.cpp src/model/trellis_expert.cu src/model/trellis_gemm.cu src/model/fp8_expert.cu src/model/device_plan.cu
              src/nano/qnano.cpp src/nano/t3.cu src/engine/nano_t3_check_cmd.cpp src/nano/s3gen.cu src/engine/nano_s3gen_check_cmd.cpp src/engine/nano_speak_cmd.cpp)
  set_source_files_properties(src/model/trellis_expert.cu src/model/trellis_gemm.cu src/model/fp8_expert.cu src/model/device_plan.cu src/nano/t3.cu src/nano/s3gen.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(qe_gpu PROPERTIES CUDA_ARCHITECTURES ${QE_CUDA_ARCH})
  target_link_libraries(qe_gpu PUBLIC qe_model qe_strata_cuda PRIVATE qe_warnings)
  target_link_libraries(istos PRIVATE qe_gpu)
  target_compile_definitions(istos PRIVATE QE_HAVE_CUDA=1)
endif()

if(QE_TESTS)
  enable_testing()
  if(QE_CUDA)
    add_executable(qe_head_rows EXCLUDE_FROM_ALL tests/bench/head_rows.cpp)
    target_link_libraries(qe_head_rows PRIVATE qe_strata_cuda qe_warnings CUDA::cudart)
    add_executable(qe_q8_producer_parity EXCLUDE_FROM_ALL tests/bench/q8_producer_parity.cu)
    set_target_properties(qe_q8_producer_parity PROPERTIES CUDA_ARCHITECTURES "${QE_CUDA_ARCH}")
    target_link_libraries(qe_q8_producer_parity PRIVATE qe_strata_cuda CUDA::cudart)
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
    tests/unit/test_trellis.cpp
    tests/unit/test_model_dispatch.cpp
    tests/unit/test_suffix_rounds.cpp
  )
  target_link_libraries(qe_unit_tests PRIVATE qe_core qe_model qe_warnings)
  target_include_directories(qe_unit_tests PRIVATE tests/unit)
  add_test(NAME unit COMMAND qe_unit_tests)
  add_test(NAME strata_suffix_drafter COMMAND qe_strata_suffix_drafter_test)
  add_test(NAME strata_draft_policy COMMAND qe_strata_draft_policy_test)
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
