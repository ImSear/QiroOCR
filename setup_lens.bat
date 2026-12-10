@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "venv-gpu\Scripts\python.exe" (
    set "BASE_PY=venv-gpu\Scripts\python.exe"
) else if exist ".runtime\cpython-3.11-windows-x86_64-none\python.exe" (
    set "BASE_PY=.runtime\cpython-3.11-windows-x86_64-none\python.exe"
) else (
    echo Run setup_gpu.ps1 first.
    exit /b 1
)
"%BASE_PY%" -m venv venv-lens
if errorlevel 1 exit /b 1
"venv-lens\Scripts\python.exe" -m pip install -r requirements-lens.txt
if errorlevel 1 exit /b 1
echo Google Lens environment ready in venv-lens.
