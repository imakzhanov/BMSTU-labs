@echo off
setlocal

rem Edit this list to select the labs to build.
set "LABS= 3 4 5 6 7 8"
if not "%~1"=="" set "LABS=%*"

for %%N in (%LABS%) do (
    echo(%%~N| findstr /r /x "[1-8]" >nul || (
        echo Invalid lab number: %%~N. Use numbers from 1 to 8. >&2
        exit /b 2
    )
)

pushd "%~dp0" || exit /b 1
set "FAILED="
for %%N in (%LABS%) do call :build %%~N
popd

if defined FAILED (
    echo Failed labs:%FAILED% >&2
    exit /b 1
)
echo Build completed for labs: %LABS%
exit /b 0

:build
echo Building lab 0%~1...
call "%~dp0lab_0%~1\report\build.cmd"
if errorlevel 1 set "FAILED=%FAILED% %~1"
exit /b 0
