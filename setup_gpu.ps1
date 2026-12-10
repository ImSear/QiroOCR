$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$uv = Join-Path $PSScriptRoot '.tools\uv\uv.exe'
if (!(Test-Path -LiteralPath $uv)) {
    New-Item -ItemType Directory -Force -Path '.tools\uv' | Out-Null
    Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '.tools\uv.zip'
    Expand-Archive -LiteralPath '.tools\uv.zip' -DestinationPath '.tools\uv' -Force
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.runtime'
& $uv python install 3.11
if ($LASTEXITCODE) { throw 'Failed to install Python 3.11.' }
$python = & $uv python find --managed-python 3.11
& $python -m venv venv-gpu
if ($LASTEXITCODE) { throw 'Failed to create venv-gpu.' }
& '.\venv-gpu\Scripts\python.exe' -m pip install -r requirements-gpu.txt -r requirements.txt
if ($LASTEXITCODE) { throw 'Failed to install GPU dependencies.' }
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
& '.\venv-gpu\Scripts\python.exe' -c 'from qiroocr.extraction.paddle_runner import OcrPool; p=OcrPool("gpu"); p._start(); print(p.status); p.close()'
if ($LASTEXITCODE) { throw 'CUDA self-check failed; see reports\paddle-worker.log.' }
Write-Host 'GPU environment ready. Run QiroOCR.exe or RUN.bat.'
