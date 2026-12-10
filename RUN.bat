@echo off
REM Launch QiroOCR without a console window using the project virtual environment.
cd /d "%~dp0"

if not exist "venv-gpu\Scripts\pythonw.exe" (
    echo Virtual environment not found in "venv-gpu".
    echo Run setup_gpu.ps1 or install dependencies first.
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
start "QiroOCR" "%~dp0venv-gpu\Scripts\pythonw.exe" -m qiroocr
