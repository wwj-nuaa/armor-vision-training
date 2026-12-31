@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat" >nul
set OV=pkg\openvino
if "%1"=="prep" (
cl /nologo /EHsc /MD /O2 /arch:AVX2 /openmp /std:c++17 /LD prep.cpp
) else (
cl /nologo /EHsc /MD /O2 /arch:AVX2 /openmp /std:c++17 /utf-8 /I%OV%\include /LD lite.cpp /link /LIBPATH:%OV%\libs openvino.lib
)
