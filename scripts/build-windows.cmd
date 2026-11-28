@echo off
rem Build + test the native port on Windows with MSVC and Ninja.
rem Usage: scripts\build-windows.cmd [debug|release|ci]   (default: release)
rem Qt location: set QT_ROOT (default C:\Qt\6.10.3\msvc2022_64).
setlocal
set PRESET=%1
if "%PRESET%"=="" set PRESET=release
if "%QT_ROOT%"=="" set QT_ROOT=C:\Qt\6.10.3\msvc2022_64

set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSINSTALL=%%i
if not defined VSINSTALL (
  echo error: Visual Studio with C++ tools not found
  exit /b 1
)
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

pushd "%~dp0.."
cmake --preset %PRESET% -DCMAKE_PREFIX_PATH="%QT_ROOT%" || goto :fail
cmake --build --preset %PRESET% || goto :fail
set PATH=%QT_ROOT%\bin;%PATH%
ctest --preset %PRESET% || goto :fail
popd
exit /b 0
:fail
popd
exit /b 1
