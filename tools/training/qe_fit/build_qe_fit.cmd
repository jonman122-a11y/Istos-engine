@echo off
rem qe_fit.exe: the engine adapter fit (src/train/fit.* and the M7 op groups) with nvcc alone.
rem   build_qe_fit.cmd <out dir>       Builds only; runs no GPU code.
setlocal
if "%~1"=="" (echo usage: build_qe_fit.cmd ^<out dir^> & exit /b 2)
rem Run from an x64 Visual Studio Developer Command Prompt with nvcc on PATH.
set ROOT=%~dp0..\..\..
set T=%ROOT%\src\train
if not exist "%~1" mkdir "%~1"
nvcc -O2 -std=c++17 -arch=sm_86 -lineinfo -I"%ROOT%\src" ^
  "%T%\common.cu" "%T%\ops_basic.cu" "%T%\ops_head.cu" "%T%\ops_dequant.cu" "%T%\ops_gdn.cu" "%T%\ops_attention.cu" ^
  "%T%\ops_moe.cu" "%T%\ops_layer.cu" "%T%\ops_fit.cu" "%T%\fit.cu" "%~dp0qe_fit.cu" ^
  -lcublas -o "%~1\qe_fit.exe" -Xcompiler /EHsc,/W3,/utf-8
exit /b %errorlevel%
