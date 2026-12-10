$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$python = Join-Path $PSScriptRoot '.runtime\cpython-3.11-windows-x86_64-none\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    $uv = Join-Path $PSScriptRoot '.tools\uv\uv.exe'
    if (Test-Path -LiteralPath $uv) {
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.runtime'
        $found = & $uv python find --managed-python 3.11 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { $python = $found }
    }
}
if (!(Test-Path -LiteralPath $python)) { & '.\setup_gpu.ps1' }
& $python -m venv venv-onejev
if ($LASTEXITCODE) { throw 'Failed to create venv-onejev.' }
& '.\venv-onejev\Scripts\python.exe' -m pip install -r requirements-onejev.txt
if ($LASTEXITCODE) { throw 'Failed to install qev.' }
& '.\venv-onejev\Scripts\python.exe' scripts/setup_onejev.py
if ($LASTEXITCODE) { throw 'Failed to prepare OneJev models.' }
Write-Host 'Optional OneJev Q8/Q6 models and visual component are ready.'
