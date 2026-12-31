@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /EHsc /MD /O2 /std:c++17 cli.cpp lite120.lib /Fe:win64\lite_cli.exe
