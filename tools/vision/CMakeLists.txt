# istos-vision.exe: Istos's own picture encoder (replaces strata-vision.exe). Self-contained: CUDA runtime + cuBLAS
# and its own sources only, no link to the engine libraries, so it cannot change how `istos` builds.
#
# From the repository root it is opt-in:  -DQE_VISION=ON (with -DQE_CUDA=ON for the exe; the CPU preprocessing test
# builds either way). The README also documents standalone CUDA and CPU-only configurations.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.26)
  project(istos_vision LANGUAGES CXX)
  include(CTest)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
  endif()
  option(QE_CUDA "Build the CUDA encoder" ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  if(QE_CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
  endif()
  set(IV_CUDA_ARCH ${CMAKE_CUDA_ARCHITECTURES})
else()
  set(IV_CUDA_ARCH ${QE_CUDA_ARCH})
endif()

# CPU part: GGUF reading, decode (vendored stb_image), preprocessing. Shared by the exe and the CPU test.
add_library(istos_vision_cpu STATIC src/gguf_reader.cpp src/preprocess.cpp)
target_include_directories(istos_vision_cpu PUBLIC src third_party)
# No fused multiply-add contraction: the float resize, normalisation and position interpolation round each
# product separately, as torch and reference.py do (MSVC's /fp:precise does not contract unless /fp:contract).
if(MSVC)
  target_compile_options(istos_vision_cpu PRIVATE /W4 /permissive- /utf-8 /EHsc /fp:precise)
else()
  target_compile_options(istos_vision_cpu PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

add_executable(istos-vision-tests tests/test_preprocess.cpp)
target_link_libraries(istos-vision-tests PRIVATE istos_vision_cpu)
if(COMMAND add_test)
  add_test(NAME istos_vision_preprocess COMMAND istos-vision-tests)
endif()

if(QE_CUDA)
  add_executable(istos-vision src/main.cpp src/encoder.cu)
  set_source_files_properties(src/encoder.cu PROPERTIES LANGUAGE CUDA)
  set_target_properties(istos-vision PROPERTIES CUDA_ARCHITECTURES "${IV_CUDA_ARCH}")
  target_link_libraries(istos-vision PRIVATE istos_vision_cpu CUDA::cudart CUDA::cublas)
  if(MSVC)
    target_compile_options(istos-vision PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/EHsc>")
  endif()
endif()
