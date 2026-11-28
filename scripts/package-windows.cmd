@echo off
rem Build, test and package the native AutoTuner on Windows.
rem Produces build\release\AutoTuner-<version>-win64-Portable.zip and
rem build\release\AutoTuner-<version>-win64-Setup.exe (needs NSIS on PATH or in
rem "%ProgramFiles(x86)%\NSIS"; without NSIS only the ZIP is produced).
rem Qt location: set QT_ROOT (default C:\Qt\6.10.3\msvc2022_64).
setlocal
if "%QT_ROOT%"=="" set QT_ROOT=C:\Qt\6.10.3\msvc2022_64

set VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSINSTALL=%%i
if not defined VSINSTALL (
  echo error: Visual Studio with C++ tools not found
  exit /b 1
)
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set GENERATORS=ZIP
where makensis >nul 2>nul && set GENERATORS=ZIP;NSIS
if exist "%ProgramFiles(x86)%\NSIS\makensis.exe" (
  set "PATH=%ProgramFiles(x86)%\NSIS;%PATH%"
  set GENERATORS=ZIP;NSIS
)

pushd "%~dp0.."
cmake --preset release -DCMAKE_PREFIX_PATH="%QT_ROOT%" || goto :fail
cmake --build --preset release || goto :fail
set PATH=%QT_ROOT%\bin;%PATH%
ctest --preset release || goto :fail
pushd build\release
cpack -G "%GENERATORS%" -C Release || (popd & goto :fail)
popd
popd
exit /b 0
:fail
popd
exit /b 1
