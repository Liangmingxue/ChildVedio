@echo off
setlocal
cd /d "%~dp0.."
set "TEXINPUTS=%CD%/components//;%TEXINPUTS%"
set "TFMFONTS=%CD%/components//;%TFMFONTS%"
set "VFFONTS=%CD%/components//;%VFFONTS%"
set "T1FONTS=%CD%/components//;%T1FONTS%"
set "ENCFONTS=%CD%/components//;%ENCFONTS%"
set "TEXFONTMAPS=%CD%/components//;%TEXFONTMAPS%"
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex
if errorlevel 1 goto failed
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex
if errorlevel 1 goto failed
pdflatex -interaction=nonstopmode -halt-on-error DEPC_SAM2_Anonymous.tex
if errorlevel 1 goto failed
echo Build completed: DEPC_SAM2_Anonymous.pdf
pause
exit /b 0
:failed
echo Build failed. Please check DEPC_SAM2_Anonymous.log.
pause
exit /b 1
