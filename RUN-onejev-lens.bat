@echo off
REM Fast engine mode: OneJev + Google Lens.
REM  - Without arguments: opens the desktop GUI (Settings > Extraction > Engine).
REM  - With arguments: CLI batch mode: RUN-onejev-lens.bat VIDEO [--rect x,y,w,h] ...
cd /d "%~dp0"
if not exist "venv-gpu\Scripts\python.exe" (
    echo venv-gpu was not found. Run setup_gpu.ps1 first.
    pause
    exit /b 1
)
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
if "%~1"=="" (
    start "QiroOCR" "%~dp0venv-gpu\Scripts\pythonw.exe" -m qiroocr
) else (
    "%~dp0venv-gpu\Scripts\python.exe" -m qiroocr_fast %*
)
