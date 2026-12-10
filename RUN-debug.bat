@echo off
REM Launch QiroOCR with a visible console window for logs and tracebacks.
cd /d "%~dp0"

if not exist "venv-gpu\Scripts\python.exe" (
    echo Virtual environment not found in "venv-gpu".
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
"%~dp0venv-gpu\Scripts\python.exe" -m qiroocr %*
pause
