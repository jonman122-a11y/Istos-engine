cmake_minimum_required(VERSION 3.22)
project(istos_gguf LANGUAGES C CXX)
if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Use MSVC x64 on Windows.")
endif()
set(LLAMA_SOURCE "" CACHE PATH "Clean local llama.cpp checkout")
if(NOT IS_DIRECTORY "${LLAMA_SOURCE}" OR NOT EXISTS "${LLAMA_SOURCE}/CMakeLists.txt")
    message(FATAL_ERROR "Set LLAMA_SOURCE to the local llama.cpp checkout.")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD WORKING_DIRECTORY "${LLAMA_SOURCE}"
                OUTPUT_VARIABLE revision OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT revision STREQUAL "d2640767401fd480bd939b18209b460b57a648a4")
    message(FATAL_ERROR "Wrong llama.cpp revision")
endif()
execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=normal --
                CMakeLists.txt cmake include src ggml vendor
                WORKING_DIRECTORY "${LLAMA_SOURCE}" OUTPUT_VARIABLE changed COMMAND_ERROR_IS_FATAL ANY)
if(changed)
    message(FATAL_ERROR "Unexpected local llama.cpp edits")
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)
foreach(flag BUILD_SHARED_LIBS GGML_NATIVE GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS
             GGML_CUDA GGML_VULKAN GGML_RPC GGML_BLAS GGML_OPENMP GGML_CCACHE
             LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_APP LLAMA_BUILD_UI
             LLAMA_BUILD_COMMON LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_OPENSSL)
    set(${flag} OFF CACHE BOOL "" FORCE)
endforeach()
set(GGML_CPU ON CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_SOURCE}" llama EXCLUDE_FROM_ALL)
add_executable(istos-gguf worker.cpp)
target_compile_features(istos-gguf PRIVATE cxx_std_20)
target_compile_options(istos-gguf PRIVATE /utf-8 /EHsc)
target_compile_definitions(istos-gguf PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(istos-gguf PRIVATE "${LLAMA_SOURCE}/vendor")
target_link_libraries(istos-gguf PRIVATE llama)
set_target_properties(istos-gguf PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_custom_command(TARGET istos-gguf POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LLAMA_SOURCE}/LICENSE"
            "$<TARGET_FILE_DIR:istos-gguf>/llama-cpp-LICENSE.txt"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/json-LICENSE.txt"
            "$<TARGET_FILE_DIR:istos-gguf>/json-LICENSE.txt"
    VERBATIM)
enable_testing()
add_test(NAME gguf-protocol COMMAND istos-gguf --selftest)
