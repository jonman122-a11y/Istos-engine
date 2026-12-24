@echo off
setlocal
rem The general Vulkan engine (src/any). No CUDA and no llama.cpp. Run in an x64 Visual Studio Developer Command Prompt with CMake, Ninja, Python 3.11 or newer and a Vulkan SDK (VULKAN_SDK).
if not defined QE_JOBS set "QE_JOBS=2"
cmake -G Ninja -S "%~dp0src\any" -B "%~dp0build-any" -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b %errorlevel%
cmake --build "%~dp0build-any" --parallel %QE_JOBS% %*
exit /b %errorlevel%
