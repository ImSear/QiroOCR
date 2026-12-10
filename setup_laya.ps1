$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache\pip-laya'
$portable = Join-Path $PSScriptRoot '.runtime\cpython-3.11-windows-x86_64-none\python.exe'
$python = Join-Path $PSScriptRoot 'venv-laya\Scripts\python.exe'
if (!(Test-Path -LiteralPath $portable)) { throw "Portable Python missing: $portable" }
if (!(Test-Path -LiteralPath $python)) {
    & $portable -m venv (Join-Path $PSScriptRoot 'venv-laya')
    if ($LASTEXITCODE) { throw 'Creating venv-laya failed.' }
}
New-Item -ItemType Directory -Force $env:HF_HOME, (Join-Path $PSScriptRoot '.tools') | Out-Null
& $python -m pip install --upgrade pip
if ($LASTEXITCODE) { throw 'Installing pip failed.' }
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE) { throw 'Installing CUDA 12.8 torch/torchvision failed.' }
$repo = Join-Path $PSScriptRoot '.tools\laya-vision'
if (!(Test-Path -LiteralPath $repo)) {
    git clone https://github.com/r33drichards/laya-vision $repo
    if ($LASTEXITCODE) { throw 'Cloning laya-vision failed.' }
}
& $python -m pip install -e $repo 'transformers>=5.3' pillow
if ($LASTEXITCODE) { throw 'Installing Laya dependencies failed.' }
& $python -c "import torch; assert torch.version.cuda and tuple(map(int, torch.version.cuda.split('.')[:2])) >= (12,8), 'CUDA 12.8+ required'; print('torch',torch.__version__, 'CUDA',torch.version.cuda)"
if ($LASTEXITCODE) { throw 'CUDA build verification failed.' }
# Loading on CPU also downloads any separately referenced backbone/processor.
$downloadCode = @'
import gc
import laya
from huggingface_hub import snapshot_download
failures = []
for model in ['thaitea/laya-vision-modernvbert-250m', 'thaitea/laya-vision-smolvlm-256m']:
    try:
        snapshot_download(model)
        agent = laya.load_vlm(model, device='cpu', dtype='fp32')
        del agent
        gc.collect()
        print('Ready:', model)
    except Exception as exc:
        failures.append(model)
        print('FAILED:', model, repr(exc))
raise SystemExit(bool(failures))
'@
& $python -c $downloadCode
if ($LASTEXITCODE) { throw 'One or more model downloads/CPU loads failed; see errors above.' }
Write-Host 'Laya ready. Run venv-laya\Scripts\python.exe scripts\laya_server.py --model thaitea/laya-vision-smolvlm-256m --port 8011'
