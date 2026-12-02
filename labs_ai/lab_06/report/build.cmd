@echo off
setlocal
cd /d "%~dp0" || exit /b 1

where pdflatex.exe >nul 2>&1
if errorlevel 1 set "PATH=%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64;%PATH%"
where pdflatex.exe >nul 2>&1 || goto :missing
where biber.exe >nul 2>&1 || goto :missing

pdflatex.exe -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed
biber.exe report || goto :failed
pdflatex.exe -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed
pdflatex.exe -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed

start "" "report.pdf"
exit /b 0

:missing
echo MiKTeX executables pdflatex.exe and biber.exe must be available.
pause
exit /b 1

:failed
echo Build failed. See the error above and report.log.
pause
exit /b 1
