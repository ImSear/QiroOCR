# GPU and CPU setup

[Español](README_GPU.es.md) · [Back to README](README.md)

QiroOCR runs on Windows and Linux with Python 3.11. Extraction uses PaddleOCR / ONNX Runtime; the bundled **QiroJudge Vision** and **QiroSign Vision** classifiers (~8.6 MB total in `models/`) run locally on CPU, while optional larger **OneJev** GGUF models use `llama.cpp`. Choose the setup that matches your system:

| System | OCR runs on | Local validation | Setup |
|---|---|---|---|
| NVIDIA GPU (GTX 16 / RTX 20 or newer) | Graphics card (CUDA) | Bundled QiroJudge (CPU) or OneJev (CUDA) | `setup_gpu.ps1` |
| AMD or Intel GPU (Windows) | Processor or DirectML (`onnxruntime-directml`) | Bundled QiroJudge (CPU) or OneJev (Vulkan) | CPU environment |
| Processor only (Windows or Linux) | Processor (`onnxruntime` / Paddle) | Bundled QiroJudge (CPU) | CPU environment |

CUDA itself does not need to be installed: the PaddlePaddle GPU wheels include the needed runtime libraries. A recent NVIDIA driver is enough.

## NVIDIA on Windows (recommended)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1
```

The script downloads [uv](https://github.com/astral-sh/uv) and Python 3.11 into `.runtime`, creates `venv-gpu`, installs `requirements-gpu.txt` and `requirements.txt`, and verifies the PaddleOCR GPU worker. If a check fails, inspect `reports\paddle-worker.log`.

In the app, open **Settings → Extraction** and click **Diagnose GPU** to run a live kernel check. **Automatic** selects the GPU when available and falls back cleanly to the CPU otherwise.

## CPU-Only / DirectML (Windows)

```powershell
py -3.11 -m venv venv-gpu
venv-gpu\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements.txt
```

`RUN.bat` and `QiroOCR.exe` look for `venv-gpu` regardless of whether it contains GPU or CPU packages. `requirements-cpu.txt` installs `onnxruntime-directml` on Windows, enabling fast ONNX OCR on CPU or any DirectML-capable GPU (AMD, Intel, or NVIDIA).

## CPU-Only (Ubuntu / Linux)

Install Qt offscreen runtime libraries if running headless tests or CLI extraction on a minimal server:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libgl1 libglib2.0-0 libxkbcommon0 libegl1 libfontconfig1 libdbus-1-3
python3.11 -m venv venv-cpu
venv-cpu/bin/python -m pip install --upgrade pip
venv-cpu/bin/python -m pip install -r requirements-cpu.txt -r requirements.txt
```

Run the CLI on CPU:

```bash
PYTHONPATH=src venv-cpu/bin/python -m qiroocr --cli \
  --video "episode.mp4" --auto-zone --device cpu --ocr-backend onnx --ocr-onnx-device cpu
```

## Bundled QiroJudge & Optional OneJev

- **QiroJudge** (`models/qiro_judge_vision.onnx`) and **QiroSign** (`models/qiro_sign_vision.onnx`) work out of the box on CPU without extra downloads or `venv-onejev`.
- To also install optional local OneJev GGUF models (`0.8b` or `4b`):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_onejev.ps1
```

This creates `venv-onejev`, downloads `llama.cpp` and weights into `models\`, or lets you pass `--llama vulkan` / `--llama cpu` to `scripts\setup_onejev.py`. Details in [OneJev and Google Lens](README_ONEJEV_LENS.md).

## Tips

- **Auto dialogue zone:** click **Auto zone** in **Prepare** (or pass `--auto-zone` on the CLI) to locate burned-in subtitle regions in seconds on CPU.
- **Selective validation** (**Settings → Validation → Review mode**) checks uncertain, flickering, or short lines in a fraction of the time.
- **Logs:** `reports\paddle-worker.log` and `reports\onejev-*.log` record worker startup details; `crash.log` captures unexpected tracebacks.
