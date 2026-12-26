cmake_minimum_required(VERSION 3.22)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(IstosAny LANGUAGES CXX)
    if(MSVC)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")  # a PC without the Visual C++ runtime runs it too
    endif()
endif()

# The general engine: GGUF families on any Vulkan GPU. Links no llama.cpp, GGML or CUDA.
find_package(Vulkan REQUIRED)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
if(NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "The general engine needs glslc")
endif()
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/programs.hpp"
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/embed.py" "${Vulkan_GLSLC_EXECUTABLE}" "${CMAKE_CURRENT_BINARY_DIR}/programs.hpp"
    DEPENDS embed.py mulfew.comp weights.glsl short.glsl grids.h context.glsl attend.comp mul.comp mulstep.comp mulmany.comp mulcoop.comp listcoop.comp ops.comp recur.comp draft.comp nearest.comp guess.comp VERBATIM)
# The processor's kernels: the plain reference, and two files for instructions this computer may lack, which share no
# inline code with the rest and are chosen when the program runs.
set(cpu_kernels cpu_scalar.cpp cpu_avx2.cpp cpu_avx512.cpp)
if(MSVC)
    set_source_files_properties(cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(cpu_scalar.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mfma;-mf16c;-ffp-contract=off")
endif()
# ws_trim: the working-set trim that every engine here shares. It writes to the journal, which is off unless asked for.
add_executable(istos-any main.cpp ../engine/protocol.cpp ../engine/ws_trim.cpp ../engine/journal.cpp ../engine/hang_watch.cpp ../util/json.cpp ${cpu_kernels} "${CMAKE_CURRENT_BINARY_DIR}/programs.hpp")
target_include_directories(istos-any PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(istos-any PRIVATE cxx_std_20)
target_compile_definitions(istos-any PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(istos-any PRIVATE Vulkan::Vulkan)
if(MSVC)   # with --cpu it starts on a PC without the Vulkan loader too: the loader is opened at its first use
    target_link_libraries(istos-any PRIVATE delayimp)
    target_link_options(istos-any PRIVATE "/DELAYLOAD:vulkan-1.dll")
endif()
install(TARGETS istos-any RUNTIME DESTINATION bin)

# The drafter's check on a real card: draft.hpp against plain decoding (src/any/DRAFT.md).
add_executable(istos-any-draft-test draft_test.cpp ../engine/protocol.cpp ${cpu_kernels} "${CMAKE_CURRENT_BINARY_DIR}/programs.hpp")
target_include_directories(istos-any-draft-test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(istos-any-draft-test PRIVATE cxx_std_20)
target_compile_definitions(istos-any-draft-test PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(istos-any-draft-test PRIVATE Vulkan::Vulkan)

# The picture encoder (PICTURES.md): a program of its own, with the picture's decoding and preparing from tools/vision.
set(vision "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/vision")
set(picture_programs)
foreach(program gemm:GEMM gemm_bf16:GEMM+BF16 transpose:TRANSPOSE norm:NORM softmax:SOFTMAX rope:ROPE)
    string(REPLACE ":" ";" program "${program}")
    list(GET program 0 name)
    list(GET program 1 macros)
    string(REPLACE "+" ";-D" macros "-D${macros}")
    set(built "${CMAKE_CURRENT_BINARY_DIR}/picture_${name}.inc")
    add_custom_command(OUTPUT "${built}"
        COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.1 -O -mfmt=c ${macros} "${CMAKE_CURRENT_SOURCE_DIR}/picture.comp" -o "${built}"
        DEPENDS picture.comp VERBATIM)
    list(APPEND picture_programs "${built}")
endforeach()
add_executable(istos-any-picture picture.cpp "${vision}/src/preprocess.cpp" "${vision}/src/gguf_reader.cpp" ${picture_programs})
target_include_directories(istos-any-picture PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${vision}/src" "${vision}/third_party")
target_compile_features(istos-any-picture PRIVATE cxx_std_20)
target_compile_definitions(istos-any-picture PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_link_libraries(istos-any-picture PRIVATE Vulkan::Vulkan)
install(TARGETS istos-any-picture RUNTIME DESTINATION bin)
