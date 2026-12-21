cmake_minimum_required(VERSION 3.22)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(IstosDirect LANGUAGES CXX)
endif()

find_package(Vulkan REQUIRED)
find_package(Python3 3.11 REQUIRED COMPONENTS Interpreter)
if(NOT Vulkan_GLSLC_EXECUTABLE)
    message(FATAL_ERROR "The standalone worker needs glslc")
endif()
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders.hpp"
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/embed.py"
            "${Vulkan_GLSLC_EXECUTABLE}" "${CMAKE_CURRENT_BINARY_DIR}/shaders.hpp"
    DEPENDS embed.py q6.comp ops.comp planes.comp prefill.comp short.comp
            q8pack.comp intdot.comp intmma.comp VERBATIM)
add_executable(istos-direct direct.cpp "${CMAKE_CURRENT_BINARY_DIR}/shaders.hpp")
target_include_directories(istos-direct PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(istos-direct PRIVATE cxx_std_17)
target_compile_definitions(istos-direct PRIVATE NOMINMAX)
target_link_libraries(istos-direct PRIVATE Vulkan::Vulkan)
install(TARGETS istos-direct RUNTIME DESTINATION bin)
