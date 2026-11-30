@echo off
setlocal
cd /d "%~dp0" || exit /b 1

pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed
biber report || goto :failed
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed
pdflatex -synctex=1 -interaction=nonstopmode -halt-on-error report.tex || goto :failed

start "" "report.pdf"
exit /b 0

:failed
echo Build failed. See the error above and report.log.
pause
exit /b 1
