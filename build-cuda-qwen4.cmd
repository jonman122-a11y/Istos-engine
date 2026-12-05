@echo off
setlocal
rem Run in an x64 Visual Studio Developer Command Prompt with CMake and Ninja on PATH.
if not defined QE_GGML_DIR set "QE_GGML_DIR=%~dp0..\llama.cpp"
if not defined QE_JOBS set "QE_JOBS=2"
cmake -G Ninja -S "%~dp0." -B "%~dp0build-cuda-qwen4" -DCMAKE_BUILD_TYPE=Release "-DQE_GGML_DIR=%QE_GGML_DIR%" -DQE_MODEL=QWEN4_35B -DQE_CUDA=ON -DQE_CUDA_ARCH=86 -DQE_TESTS=OFF
if errorlevel 1 exit /b %errorlevel%
cmake --build "%~dp0build-cuda-qwen4" --parallel %QE_JOBS% %*
exit /b %errorlevel%
