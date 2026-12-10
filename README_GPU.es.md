# Configuración con GPU o CPU

[English](README_GPU.md) · [Volver al README](README.es.md)

QiroOCR funciona en Windows y Linux con Python 3.11. La extracción usa PaddleOCR / ONNX Runtime; los clasificadores incluidos **QiroJudge Vision** y **QiroSign Vision** (~8,6 MB en `models/`) se ejecutan en CPU sin descargas adicionales, mientras que los modelos opcionales **OneJev** GGUF usan `llama.cpp`. Elige la instalación adecuada para tu equipo:

| Equipo | El OCR se ejecuta en | Validación local | Instalación |
|---|---|---|---|
| Tarjeta NVIDIA (GTX 16 / RTX 20 o posterior) | Tarjeta gráfica (CUDA) | QiroJudge incluido (CPU) u OneJev (CUDA) | `setup_gpu.ps1` |
| Gráfica AMD o Intel (Windows) | Procesador o DirectML (`onnxruntime-directml`) | QiroJudge incluido (CPU) u OneJev (Vulkan) | Entorno CPU |
| Solo procesador (Windows o Linux) | Procesador (`onnxruntime` / Paddle) | QiroJudge incluido (CPU) | Entorno CPU |

No necesitas instalar CUDA por separado: los paquetes GPU de PaddlePaddle ya incluyen el entorno necesario; basta un controlador NVIDIA reciente.

## NVIDIA en Windows (recomendado)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_gpu.ps1
```

El script descarga [uv](https://github.com/astral-sh/uv) y Python 3.11 en `.runtime`, crea `venv-gpu`, instala `requirements-gpu.txt` y `requirements.txt`, y comprueba que el trabajador de PaddleOCR arranque con la tarjeta gráfica. Si falla, revisa `reports\paddle-worker.log`.

Dentro de la aplicación, abre **Ajustes → Extracción** y pulsa **Diagnosticar GPU** para comprobar el dispositivo activo. **Automático** selecciona la gráfica cuando funciona y recurre al procesador en caso contrario.

## Solo CPU o DirectML (Windows)

```powershell
py -3.11 -m venv venv-gpu
venv-gpu\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements.txt
```

Tanto `RUN.bat` como `QiroOCR.exe` utilizan `venv-gpu` con independencia de que contenga paquetes GPU o CPU. `requirements-cpu.txt` instala `onnxruntime-directml` en Windows, lo que permite usar OCR rápido ONNX en procesador o en cualquier gráfica compatible con DirectML (AMD, Intel o NVIDIA).

## Solo CPU (Ubuntu / Linux)

Instala las librerías del sistema requeridas para Qt sin pantalla (tests o CLI) si tu servidor es mínimo:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libgl1 libglib2.0-0 libxkbcommon0 libegl1 libfontconfig1 libdbus-1-3
python3.11 -m venv venv-cpu
venv-cpu/bin/python -m pip install --upgrade pip
venv-cpu/bin/python -m pip install -r requirements-cpu.txt -r requirements.txt
```

Ejecución por CLI solo en CPU:

```bash
PYTHONPATH=src venv-cpu/bin/python -m qiroocr --cli \
  --video "episodio.mp4" --auto-zone --device cpu --ocr-backend onnx --ocr-onnx-device cpu
```

## QiroJudge incluido y OneJev opcional

- **QiroJudge** (`models/qiro_judge_vision.onnx`) y **QiroSign** (`models/qiro_sign_vision.onnx`) funcionan de serie en CPU sin descargas adicionales ni `venv-onejev`.
- Si deseas usar además los modelos locales OneJev GGUF (`0.8b` o `4b`):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_onejev.ps1
```

Esto crea `venv-onejev` y descarga `llama.cpp` y los pesos en `models\`. En equipos sin CUDA puedes pasar `--llama vulkan` o `--llama cpu` a `scripts\setup_onejev.py`. Más detalles en [OneJev y Google Lens](README_ONEJEV_LENS.es.md).

## Consejos

- **Zona automática de diálogos:** pulsa **Auto-detectar zona** en **Preparar** (o `--auto-zone` en CLI) para localizar la caja de subtítulos en segundos en CPU.
- **Validación selectiva** (**Ajustes → Validación → Modo de revisión**) revisa solo líneas cortas, dudosas o parpadeantes en una fracción del tiempo.
- **Registros:** `reports\paddle-worker.log` y `reports\onejev-*.log` muestran errores de arranque; `crash.log` guarda trazas inesperadas.
