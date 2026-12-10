"""QiroOCR Setup Wizard (step-by-step Windows installer).

Bundles the application payload (payload.zip) and QiroJudge Vision ONNX as the primary visual
validator; on the target machine it sets up portable Python 3.11 (uv), the PaddleOCR environment
(GPU or CPU), Google Lens, initial configuration, shortcuts, and the uninstaller (plus optional
OneJev validators only if requested by the user).

Modes:
    QiroOCR-Setup.exe                  -> installation wizard
    QiroOCR-Setup.exe --uninstall      -> uninstall (invoked by Uninstall QiroOCR.exe)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

APP = "QiroOCR"
VERSION = "4.1.0"
PUBLISHER = "QiroOCR"
NO_WINDOW = 0x08000000
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\QiroOCR"
UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
QEV_URL = "https://github.com/OmniJev/OneJev/archive/81ce62f1597c91e46767d4d02d6ac2e18534fe94.zip"
PADDLE_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/{}/"
LLAMA_TAG = "b11326"
# Optional decision models: (repo, folder, large file suffixes).
MODEL_FILES = {
    "0.8b": ("mradermacher/OneJev-0.8B-GGUF", "models/onejev-0.8b", (".Q8_0.gguf", ".mmproj-Q8_0.gguf")),
    "0.8b-q4": ("mradermacher/OneJev-0.8B-GGUF", "models/onejev-0.8b", (".Q4_K_M.gguf", ".mmproj-Q8_0.gguf")),
    "4b-q8": ("mradermacher/OneJev-4B-GGUF", "models/onejev", (".Q8_0.gguf", ".mmproj-Q8_0.gguf")),
    "4b-q6": ("mradermacher/OneJev-4B-GGUF", "models/onejev", (".Q6_K.gguf", ".mmproj-Q8_0.gguf")),
}
MODEL_KEYS = ("0.8b", "0.8b-q4", "4b-q8", "4b-q6", "custom")
# Install variants: PaddleOCR backend + llama.cpp build for optional OneJev.
#   ocr: "gpu" (PaddlePaddle CUDA) or "cpu" · llama: cuda-13.4 / cuda-12.4 / vulkan / cpu
#   driver: minimum NVIDIA driver major version (0 = NVIDIA not required)
VARIANTS = {
    "nvidia-cuda-12.9": {"ocr": "gpu", "cu": "cu129", "llama": "cuda-13.4", "driver": 580},
    "nvidia-cuda-12.6": {"ocr": "gpu", "cu": "cu126", "llama": "cuda-12.4", "driver": 561},
    "nvidia-cuda-11.8": {"ocr": "gpu", "cu": "cu118", "llama": "vulkan", "driver": 452},
    "vulkan": {"ocr": "cpu", "cu": "", "llama": "vulkan", "driver": 0},
    "cpu": {"ocr": "cpu", "cu": "", "llama": "cpu", "driver": 0},
}
PADDLE_VERSION = "3.3.0"


ONNXRUNTIME = "onnxruntime-directml==1.24.4"


def paddle_requirement(variant: str) -> str:
    v = VARIANTS[variant]
    return f"paddlepaddle-gpu=={PADDLE_VERSION}" if v["ocr"] == "gpu" else f"paddlepaddle=={PADDLE_VERSION}"


def laptop(variant: str) -> bool:
    """Non-CUDA variants (CPU or AMD/Intel GPUs): configure lightweight defaults."""
    return VARIANTS[variant]["ocr"] != "gpu"


def extra_requirements(variant: str) -> list:
    """All variants use ONNX Runtime DirectML/CPU for QiroJudge Vision, QiroSign, and QiroFast."""
    return [ONNXRUNTIME]


def recommend_variant(gpu: dict | None) -> str:
    if not gpu:
        return "cpu"
    major = driver_major(gpu["driver"])
    name = gpu["name"].upper()
    if major >= 580 or "RTX 50" in name:
        return "nvidia-cuda-12.9"           # RTX 50 (Blackwell) GPUs require CUDA 12.8+
    if major >= 561:
        return "nvidia-cuda-12.6"
    if major >= 452:
        return "nvidia-cuda-11.8"
    return "vulkan"


def exe_dir() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()


def find_packages() -> dict:
    """Offline bundles located next to setup.exe: {variant: .7z base path (without .001)}."""
    found = {}
    for part in sorted(exe_dir().glob("QiroOCR-v*-windows-*.7z.001")):
        variant = part.name.split("-windows-", 1)[1][: -len(".7z.001")]
        if variant in VARIANTS:
            found[variant] = part.with_suffix("")          # .../QiroOCR-v4.1.0-windows-cpu.7z
    return found


def own_variant() -> str | None:
    """If named ...-windows-<variant>-Setup.exe, preselect that variant automatically."""
    name = Path(sys.executable).name if getattr(sys, "frozen", False) else ""
    m = re.search(r"-windows-(.+?)-Setup\.exe$", name, re.I)
    return m.group(1).lower() if m and m.group(1).lower() in VARIANTS else None


# Paths preserved during upgrades and (when requested) uninstalls.
USER_DATA = ("config.json", "sessions", ".cache")

# Approximate sizes (GB) shown on the Components page and used for free-space checks.
SIZE = {"base": 0.2, "python": 0.1, "gpu": 5.5, "cpu": 1.8, "lens": 0.15,
        "onejev_env": 0.9, "llama": 0.75, "0.8b": 1.2, "0.8b-q4": 0.55, "4b-q8": 5.2, "4b-q6": 4.3,
        "custom": 0}
DEFAULT_MODEL = ""
DEFAULT_MODEL_LAPTOP = ""          # QiroJudge Vision ONNX is bundled and default everywhere
MODEL_NAMES = {"0.8b": "OneJev-0.8B Q8_0", "0.8b-q4": "OneJev-0.8B Q4_K_M", "4b-q8": "OneJev-4B Q8_0",
               "4b-q6": "OneJev-4B Q6_K", "custom": "custom"}


def resource(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / name


# ── Localized UI strings (es / en) ─────────────────────────────────────────────
LANG = {"code": "en"}
TEXT = {
    "title": ("Instalación de QiroOCR", "QiroOCR Setup"),
    "welcome_title": ("Bienvenido a QiroOCR", "Welcome to QiroOCR"),
    "welcome_sub": ("Este asistente instalará QiroOCR y dejará todo configurado.",
                    "This wizard installs QiroOCR and sets everything up."),
    "welcome_body": (
        "QiroOCR extrae los subtítulos incrustados en los vídeos y los guarda como .ass / .srt.\n\n"
        "En los siguientes pasos elegirás la carpeta, el modo de procesamiento (tarjeta gráfica "
        "NVIDIA o procesador), los componentes opcionales y tus preferencias. Después el "
        "instalador descargará lo necesario y configurará la app.\n\n"
        "Necesitas conexión a Internet durante la instalación.",
        "QiroOCR extracts hard-coded subtitles from videos and saves them as .ass / .srt.\n\n"
        "In the next steps you will choose the folder, the processing mode (NVIDIA graphics card "
        "or processor), optional components and your preferences. Then the installer downloads "
        "what is needed and configures the app.\n\n"
        "An Internet connection is required during installation."),
    "lang_label": ("Idioma del instalador y de la app:", "Installer and app language:"),
    "license_title": ("Licencia y avisos", "License & Notices"),
    "license_sub": ("Licencia de QiroOCR y avisos de componentes de terceros.",
                    "QiroOCR license and third-party component notices."),
    "license_ok": ("He leído y acepto la licencia y los avisos para continuar",
                   "I have read and accept the license and notices"),
    "folder_title": ("Carpeta de instalación", "Install folder"),
    "folder_sub": ("Dónde se instalará QiroOCR. No hacen falta permisos de administrador.",
                   "Where QiroOCR will be installed. No administrator rights needed."),
    "browse": ("Examinar…", "Browse…"),
    "free": ("Espacio libre en la unidad: {} GB", "Free space on the drive: {} GB"),
    "non_ascii": ("La ruta tiene acentos o caracteres especiales: PaddleOCR puede fallar. "
                  "Usa una ruta sin acentos (por ejemplo C:\\QiroOCR).",
                  "The path has accents or special characters: PaddleOCR may fail. "
                  "Use a plain path (for example C:\\QiroOCR)."),
    "too_long": ("La ruta es demasiado larga ({} caracteres): Windows no admite las rutas internas "
                 "de PaddleOCR. Usa una más corta, de 60 caracteres como máximo.",
                 "The path is too long ({} characters): Windows cannot handle PaddleOCR's internal "
                 "paths. Use a shorter one, 60 characters at most."),
    "existing": ("Ya hay una instalación aquí: se actualizará y se conservarán tus ajustes, "
                 "presets, sesiones y modelos descargados.",
                 "There is already an installation here: it will be updated and your settings, "
                 "presets, sessions and downloaded models will be kept."),
    "hw_title": ("Procesamiento", "Processing"),
    "hw_sub": ("Con una tarjeta NVIDIA la extracción es mucho más rápida.",
               "With an NVIDIA card extraction is much faster."),
    "gpu_found": ("Tarjeta detectada: {}  ·  {} GB de memoria  ·  controlador {}",
                  "Card detected: {}  ·  {} GB memory  ·  driver {}"),
    "gpu_none": ("No se detectó una tarjeta NVIDIA. Se usará el procesador (más lento); la validación "
                 "visual con QiroJudge Vision sigue disponible.",
                 "No NVIDIA card detected. The processor will be used (slower); visual validation "
                 "with QiroJudge Vision remains available."),
    "v_nvidia-cuda-12.9": ("NVIDIA · CUDA 12.9 — RTX 50/40/30/20, controlador 580+",
                           "NVIDIA · CUDA 12.9 — RTX 50/40/30/20, driver 580+"),
    "v_nvidia-cuda-12.6": ("NVIDIA · CUDA 12.6 — GTX 16 / RTX 20–40, controlador 561+",
                           "NVIDIA · CUDA 12.6 — GTX 16 / RTX 20–40, driver 561+"),
    "v_nvidia-cuda-11.8": ("NVIDIA · CUDA 11.8 — tarjetas y controladores antiguos (452+)",
                           "NVIDIA · CUDA 11.8 — older cards and drivers (452+)"),
    "v_vulkan": ("AMD / Intel / otras GPU (Vulkan / DirectML) — OCR y QiroJudge Vision acelerados",
                 "AMD / Intel / other GPUs (Vulkan / DirectML) — accelerated OCR and QiroJudge Vision"),
    "v_cpu": ("Solo procesador (CPU) — funciona en cualquier equipo",
              "Processor only (CPU) — works on any computer"),
    "vd_gpu": ("Motor completo (ONNX/Paddle) y QiroJudge Vision en la tarjeta NVIDIA. No hace falta instalar CUDA: va "
               "incluido. ≈ 5.5 GB.", "Complete engine (ONNX/Paddle) and QiroJudge Vision on the NVIDIA card. No need to "
               "install CUDA: it is included. ≈ 5.5 GB."),
    "vd_vulkan": ("Para tarjetas sin CUDA (Radeon, Intel Arc/Iris). OCR rápido y QiroJudge Vision usan "
                  "DirectML/CPU. ≈ 2.0 GB.", "For cards without CUDA (Radeon, Intel Arc/Iris). Fast OCR "
                  "and QiroJudge Vision use DirectML/CPU. ≈ 2.0 GB."),
    "vd_cpu": ("OCR rápido y QiroJudge Vision con ONNX Runtime en el procesador: ≈ 10 min por episodio "
               "de 20 min (depende del procesador). ≈ 1.8 GB.",
               "Fast OCR and QiroJudge Vision with ONNX Runtime on the processor: ≈ 10 min per 20-min "
               "episode (depends on the processor). ≈ 1.8 GB."),
    "oj_cpu": ("En el procesador el modelo opcional OneJev es lento: añade unos 8 min por episodio de "
               "20 min. Con QiroJudge Vision (incluido) no hace falta.",
               "On the processor the optional OneJev model is slow: it adds about 8 min per 20-min "
               "episode. With QiroJudge Vision (included) it is not needed."),
    "recommended": ("recomendado para este equipo", "recommended for this computer"),
    "offline_pkg": ("paquete sin Internet encontrado", "offline package found"),
    "needs_nvidia": ("necesita una tarjeta NVIDIA", "needs an NVIDIA card"),
    "driver_low": ("tu controlador ({}) es antiguo para esta opción", "your driver ({}) is too old for this option"),
    "offline_note": ("Se instalará sin Internet desde: {}", "Will install offline from: {}"),
    "online_note": ("Se descargará lo necesario de Internet.", "What is needed will be downloaded from the Internet."),
    "big_online": ("El modelo 4B no va en el paquete: se descargará de Internet.",
                   "The 4B model is not in the package: it will be downloaded from the Internet."),
    "s_unpack": ("Descomprimiendo el paquete sin Internet", "Unpacking the offline package"),
    "s_cleanup": ("Limpiando archivos temporales", "Cleaning up temporary files"),
    "mode_gpu": ("Tarjeta gráfica NVIDIA (CUDA 12.9) — recomendado", "NVIDIA graphics card (CUDA 12.9) — recommended"),
    "mode_gpu_d": ("Motor completo en la GPU. Descarga ≈ 3 GB, ocupa ≈ 5.5 GB.",
                   "Complete engine on the GPU. Downloads ≈ 3 GB, takes ≈ 5.5 GB."),
    "mode_cpu": ("Solo procesador (CPU)", "Processor only (CPU)"),
    "mode_cpu_d": ("Funciona en cualquier equipo, varias veces más lento. Ocupa ≈ 1.8 GB.",
                   "Works on any computer, several times slower. Takes ≈ 1.8 GB."),
    "driver_old": ("El controlador {} es antiguo: instala el controlador NVIDIA 580 o superior "
                   "antes de usar la app.", "Driver {} is old: install NVIDIA driver 580 or newer "
                   "before using the app."),
    "comp_title": ("Componentes", "Components"),
    "comp_sub": ("Elige qué más instalar. Puedes cambiarlo luego en Ajustes.",
                 "Choose what else to install. You can change it later in Settings."),
    "lens": ("Google Lens — relectura de líneas dudosas (recomendado)",
             "Google Lens — re-reads doubtful lines (recommended)"),
    "lens_d": ("Mejora el texto de las líneas con poca confianza. Envía recortes del subtítulo a "
               "Google y necesita Internet al extraer. ≈ 150 MB.",
               "Improves the text of low-confidence lines. Sends subtitle crops to Google and "
               "needs Internet while extracting. ≈ 150 MB."),
    "qirojudge": ("Validación visual con QiroJudge Vision (ONNX) — incluido",
                  "Visual validation with QiroJudge Vision (ONNX) — included"),
    "qirojudge_d": ("Modelo ONNX ultraligero (~4 MB) incluido de serie: valida cada línea contra el vídeo "
                    "al instante en GPU o CPU, sin descargas ni servidor adicional.",
                    "Ultralight ONNX model (~4 MB) bundled by default: validates each line against the "
                    "video instantly on GPU or CPU, with no extra downloads or server."),
    "onejev": ("Validadores alternativos opcionales (OneJev)",
               "Optional alternative validators (OneJev)"),
    "onejev_d": ("Opcional (sólo si el usuario lo solicita): modelos locales GGUF adicionales (1–7 GB de "
                 "descarga). No son necesarios si usas QiroJudge Vision.",
                 "Optional (user-requested only): additional local GGUF models (1–7 GB download). "
                 "Not needed when using QiroJudge Vision."),
    "oj_none": ("QiroJudge Vision ONNX (incluido · recomendado)",
                "QiroJudge Vision ONNX (included · recommended)"),
    "oj_08": ("OneJev-0.8B (opcional, GGUF local) · ≈ 2.9 GB",
              "OneJev-0.8B (optional, local GGUF) · ≈ 2.9 GB"),
    "oj_4q8": ("OneJev-4B Q8_0 — más lento, ≥ 8 GB de memoria gráfica · ≈ 6.9 GB",
               "OneJev-4B Q8_0 — slower, ≥ 8 GB graphics memory · ≈ 6.9 GB"),
    "oj_4q6": ("OneJev-4B Q6_K — más lento, ≥ 7 GB de memoria gráfica · ≈ 6 GB",
               "OneJev-4B Q6_K — slower, ≥ 7 GB graphics memory · ≈ 6 GB"),
    "oj_08q4": ("OneJev-0.8B Q4_K_M — ≈ 35 % más rápido en procesador/gráfica integrada · ≈ 0.6 GB",
                "OneJev-0.8B Q4_K_M — ≈ 35 % faster on processor/integrated graphics · ≈ 0.6 GB"),
    "oj_custom": ("Mi propio modelo (se configura después en Ajustes → Validación visual)",
                  "My own model (set up later in Settings → Visual validation)"),
    "oj_default": ("Validador predeterminado:", "Default validator:"),
    "s_downloads": ("Descargando llama.cpp y los modelos de decisión", "Downloading llama.cpp and the decision models"),
    "t_wait": ("en espera", "waiting"), "t_ok": ("listo", "done"), "t_fail": ("error", "error"),
    "t_skip": ("omitido", "skipped"),
    "oj_vram": ("Tu tarjeta tiene {} GB: el 4B puede quedarse sin memoria. Usa el 0.8B.",
                "Your card has {} GB: the 4B may run out of memory. Use the 0.8B."),
    "presets": ("Incluir mis presets ({}): {}", "Include my presets ({}): {}"),
    "prefs_title": ("Preferencias", "Preferences"),
    "prefs_sub": ("La configuración inicial de la app.", "The app's initial configuration."),
    "ocr_lang": ("Idioma de los subtítulos:", "Subtitle language:"),
    "formats": ("Formatos de salida:", "Output formats:"),
    "save_where": ("Guardar los subtítulos:", "Save subtitles:"),
    "save_video": ("Junto al vídeo", "Next to the video"),
    "save_folder": ("En esta carpeta:", "In this folder:"),
    "autosave": ("Guardar la sesión mientras extrae (recuperable si se cierra)",
                 "Save the session while extracting (recoverable if closed)"),
    "desktop": ("Crear acceso directo en el escritorio", "Create a desktop shortcut"),
    "startmenu": ("Crear acceso en el menú Inicio", "Create a Start menu entry"),
    "summary_title": ("Listo para instalar", "Ready to install"),
    "summary_sub": ("Revisa lo elegido. Pulsa «Instalar» para empezar.",
                    "Review your choices. Press “Install” to start."),
    "install_btn": ("Instalar", "Install"),
    "work_title": ("Instalando", "Installing"),
    "work_sub": ("Puede tardar entre 10 y 40 minutos según tu conexión.",
                 "It may take 10 to 40 minutes depending on your connection."),
    "show_log": ("Ver detalles", "Show details"),
    "done_title": ("Instalación terminada", "Installation complete"),
    "done_ok": ("QiroOCR está instalado y configurado.", "QiroOCR is installed and configured."),
    "done_warn": ("QiroOCR está instalado, con avisos:", "QiroOCR is installed, with warnings:"),
    "done_fail": ("La instalación no terminó: {}\n\nPuedes volver a ejecutar el instalador: "
                  "continuará donde se quedó.", "Installation did not finish: {}\n\nYou can run "
                  "the installer again: it continues where it stopped."),
    "launch": ("Abrir QiroOCR ahora", "Open QiroOCR now"),
    "cancel_q": ("¿Cancelar la instalación?", "Cancel the installation?"),
    "yes_space": ("Hace falta ≈ {} GB y la unidad tiene {} GB libres.",
                  "≈ {} GB are needed and the drive has {} GB free."),
    "un_title": ("Desinstalar QiroOCR", "Uninstall QiroOCR"),
    "un_q": ("Se eliminará QiroOCR de:\n{}", "QiroOCR will be removed from:\n{}"),
    "un_keep": ("Conservar mis ajustes, presets y sesiones", "Keep my settings, presets and sessions"),
    "un_keep_models": ("Conservar los modelos descargados (para reinstalar más rápido)",
                       "Keep the downloaded models (for a faster reinstall)"),
    "un_btn": ("Desinstalar", "Uninstall"),
    "un_done": ("QiroOCR se ha desinstalado.", "QiroOCR has been uninstalled."),
    "un_left": ("Algunos archivos no se pudieron borrar (¿la app sigue abierta?):\n{}",
                "Some files could not be deleted (is the app still open?):\n{}"),
    # pasos
    "s_files": ("Copiando los archivos de QiroOCR", "Copying QiroOCR files"),
    "s_uv": ("Descargando el gestor de Python (uv)", "Downloading the Python manager (uv)"),
    "s_python": ("Instalando Python 3.11 portátil", "Installing portable Python 3.11"),
    "s_main": ("Instalando el Motor completo y la interfaz (la parte más larga)",
               "Installing the Complete engine and the interface (the longest part)"),
    "s_test": ("Comprobando la tarjeta gráfica", "Checking the graphics card"),
    "s_lens": ("Instalando Google Lens", "Installing Google Lens"),
    "s_oj_env": ("Instalando el servidor de OneJev", "Installing the OneJev server"),
    "s_oj_models": ("Descargando llama.cpp y el modelo OneJev", "Downloading llama.cpp and the OneJev model"),
    "s_config": ("Guardando la configuración", "Saving the configuration"),
    "s_shortcuts": ("Creando accesos directos y el desinstalador", "Creating shortcuts and the uninstaller"),
    "w_gpu_test": ("La prueba de la GPU falló: se configuró el modo CPU. Revisa el controlador NVIDIA "
                   "y cambia el dispositivo en Ajustes cuando funcione.",
                   "The GPU test failed: CPU mode was configured. Check the NVIDIA driver and switch "
                   "the device in Settings once it works."),
    "w_onejev": ("OneJev no se pudo instalar ({}); la app funciona sin validación.",
                 "OneJev could not be installed ({}); the app works without validation."),
    "w_lens": ("Google Lens no se pudo instalar ({}); la app funciona sin él.",
               "Google Lens could not be installed ({}); the app works without it."),
    "yes": ("Sí", "Yes"), "no": ("No", "No"),
    "sum_folder": ("Carpeta", "Folder"), "sum_mode": ("Procesamiento", "Processing"),
    "sum_comp": ("Componentes", "Components"), "sum_val": ("Validación visual", "Visual validation"),
    "sum_prefs": ("Preferencias", "Preferences"), "sum_space": ("Espacio necesario", "Space needed"),
}


def T(key: str, *args) -> str:
    es, en = TEXT[key]
    text = en if LANG["code"] == "en" else es
    return text.format(*args) if args else text


# ── System utilities ───────────────────────────────────────────────────────────
def detect_gpu() -> dict | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW).stdout.strip()
    except Exception:
        return None
    if not out:
        return None
    name, mem, driver = [x.strip() for x in out.splitlines()[0].split(",")[:3]]
    try:
        mem_gb = round(float(mem) / 1024, 1)
    except ValueError:
        mem_gb = 0.0
    return {"name": name, "vram": mem_gb, "driver": driver}


def driver_major(driver: str) -> int:
    try:
        return int(driver.split(".")[0])
    except (ValueError, IndexError):
        return 0


def free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return round(shutil.disk_usage(probe).free / 1024 ** 3, 1)
    except OSError:
        return 0.0


_SSL_CONTEXT: list = []
_CA_LOCK = threading.Lock()


def ssl_context() -> ssl.SSLContext:
    """Windows certificate store + Mozilla root bundle (certifi).

    Windows fetches roots on demand and Python only sees cached ones, which can fail on fresh
    machines with "unable to get local issuer certificate". Custom antivirus/proxy roots remain
    available via the Windows store.
    """
    if not _SSL_CONTEXT:
        ctx = ssl.create_default_context()
        try:
            import certifi
            ctx.load_verify_locations(certifi.where())
        except (ImportError, OSError, ssl.SSLError):
            pass
        _SSL_CONTEXT.append(ctx)
    return _SSL_CONTEXT[0]


def ca_bundle(folder: Path) -> str:
    """Write combined Mozilla + Windows CA roots to a PEM file for uv, pip, and huggingface_hub."""
    pems = []
    try:
        import certifi
        pems.append(Path(certifi.where()).read_text(encoding="ascii", errors="ignore"))
    except (ImportError, OSError):
        pass
    for store in ("ROOT", "CA"):
        try:
            for der, encoding, trust in ssl.enum_certificates(store):
                if encoding == "x509_asn" and (trust is True or "1.3.6.1.5.5.7.3.1" in trust):
                    pems.append(ssl.DER_cert_to_PEM_cert(der))
        except (AttributeError, OSError, ssl.SSLError):
            pass
    if not pems:
        return ""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "ca-bundle.pem"
        path.write_text("\n".join(pems), encoding="ascii", errors="ignore")
        return str(path)
    except OSError:
        return ""


def _cert_error(exc: BaseException) -> bool:
    reason = getattr(exc, "reason", exc)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason)


def default_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Programs" / APP


def bundled_presets() -> dict:
    path = resource("presets.json")
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"presets": [], "active_preset_id": None}


def make_shortcut(link: Path, target: Path, workdir: Path, icon: Path, args: str = "") -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:Q_LINK);"
        "$s.TargetPath=$env:Q_TARGET;$s.WorkingDirectory=$env:Q_DIR;"
        "$s.IconLocation=$env:Q_ICON;$s.Arguments=$env:Q_ARGS;$s.Save()")
    env = dict(os.environ, Q_LINK=str(link), Q_TARGET=str(target), Q_DIR=str(workdir),
               Q_ICON=str(icon), Q_ARGS=args)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                   env=env, check=True, capture_output=True, timeout=60, creationflags=NO_WINDOW)


def shortcut_paths() -> dict:
    desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    try:  # escritorio redirigido (OneDrive, etc.)
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0010, None, 0, buf) == 0:
            desktop = Path(buf.value)
    except Exception:
        pass
    menu = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / APP
    return {"desktop": desktop / f"{APP}.lnk", "menu_dir": menu}


def register_uninstall(root: Path, size_gb: float) -> None:
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
        values = {
            "DisplayName": APP, "DisplayVersion": VERSION, "Publisher": PUBLISHER,
            "InstallLocation": str(root), "DisplayIcon": str(root / f"{APP}.exe"),
            "UninstallString": f'"{root / "Uninstall QiroOCR.exe"}" --uninstall',
        }
        for name, value in values.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        winreg.SetValueEx(key, "EstimatedSize", 0, winreg.REG_DWORD, int(size_gb * 1024 * 1024))
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)


# ── Installer engine ───────────────────────────────────────────────────────────
class StepFailed(Exception):
    pass


class Installer(QThread):
    """Dependency-aware installer: downloads llama.cpp/models while Python and PaddleOCR install,
    and prepares Python environments concurrently when independent.
    """
    log = Signal(str)
    step = Signal(int, int, str)        # completed tasks, total, last task title
    sub = Signal(str)                   # current line detail
    task = Signal(str, str, str)        # tarea, estado (wait/run/ok/skip/fail), detalle
    finished_ok = Signal(list)          # avisos
    failed = Signal(str)

    WORKERS = 4

    def __init__(self, opts: dict):
        super().__init__()
        self.o = opts
        self.root = Path(opts["dir"])
        self.procs: set = set()
        self.cancelled = False
        self.warnings: list[str] = []
        self.python: Path | None = None
        self._logfile = None
        self._local = threading.local()
        self._lock = threading.Lock()

    @property
    def proc(self):
        return getattr(self._local, "proc", None)

    # utilidades
    def cancel(self) -> None:
        self.cancelled = True
        for proc in list(self.procs):
            if proc.poll() is None:
                try:
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, creationflags=NO_WINDOW)
                except Exception:
                    pass

    def _emit(self, line: str) -> None:
        key = getattr(self._local, "key", "")
        tagged = f"[{key[2:]}] {line}" if key else line
        self.log.emit(tagged)
        with self._lock:
            if self._logfile:
                self._logfile.write(tagged + "\n")
                self._logfile.flush()

    def _detail(self, text: str) -> None:
        """Progress detail for the active task thread."""
        key = getattr(self._local, "key", "")
        self.sub.emit(text)
        if key:
            self.task.emit(key, "run", text)

    def env(self) -> dict:
        env = dict(os.environ)
        env.update(PYTHONUTF8="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1",
                   UV_PYTHON_INSTALL_DIR=str(self.root / ".runtime"), UV_LINK_MODE="copy",
                   HF_HOME=str(self.root / ".cache" / "huggingface"),
                   PYTHONPATH=str(self.root / "src"))
        env.pop("PYTHONHOME", None)
        with _CA_LOCK:                      # tasks run across multiple threads
            if not hasattr(self, "_ca"):
                self._ca = ca_bundle(self.root / ".cache" / "certs")
        if self._ca:
            env.update(SSL_CERT_FILE=self._ca, REQUESTS_CA_BUNDLE=self._ca)
        return env

    def run_cmd(self, args: list, what: str, timeout: float | None = None) -> str:
        if self.cancelled:
            raise StepFailed("cancelled")
        self._emit("> " + " ".join(f'"{a}"' if " " in str(a) else str(a) for a in args))
        proc = subprocess.Popen([str(a) for a in args], cwd=str(self.root), env=self.env(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=NO_WINDOW, text=True, encoding="utf-8",
                                errors="replace", bufsize=1)
        self._local.proc = proc
        self.procs.add(proc)
        start, tail = time.monotonic(), []
        for raw in proc.stdout:
            for line in raw.replace("\r", "\n").splitlines():
                line = line.rstrip()
                if not line:
                    continue
                self._emit(line)
                tail = (tail + [line])[-30:]
                short = re.sub(r"\s+", " ", line)[:110]
                if re.match(r"(Collecting|Downloading|Installing|Installed|Successfully|Building|Downloaded|Prepared|Resolved)", short) \
                        or "%" in short:
                    self._detail(short)
            if timeout and time.monotonic() - start > timeout and proc.poll() is None:
                # Kill only this timed-out child process; other installer tasks keep running.
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               capture_output=True, creationflags=NO_WINDOW)
        code = proc.wait()
        self.procs.discard(proc)
        self._local.proc = None
        if self.cancelled:
            raise StepFailed("cancelled")
        if code:
            raise StepFailed(f"{what} (exit code {code}): " + " | ".join(tail[-3:]))
        return "\n".join(tail)

    # steps
    @property
    def offline(self) -> bool:
        return bool(self.o.get("package"))

    @property
    def pkg(self) -> Path:
        return self.root / ".package" / "package"

    def models(self) -> list:
        """Selected optional OneJev model keys (empty when using QiroJudge Vision only)."""
        raw_models = self.o.get("models")
        if raw_models is None:
            fallback = self.o.get("onejev", "none")
            raw_models = [fallback] if fallback not in ("none", "qirojudge", "") else []
        chosen = [m for m in raw_models if m not in ("none", "qirojudge", "")]
        if "0.8b" in chosen and laptop(self.o["variant"]) and "0.8b-q4" not in chosen:
            chosen.append("0.8b-q4")             # Q4 default on laptops; keep Q8 if switched in Settings
        return chosen

    def plan(self) -> list:
        """[(task_key, fn, dependencies)]: order only matters along dependency edges."""
        o = self.o
        get = "s_unpack" if self.offline else "s_uv"
        tasks = [("s_files", self.s_files, ()), (get, self.s_unpack if self.offline else self.s_uv, ())]
        models = [m for m in self.models() if m != "custom"]
        decision = bool(self.models())
        if models and not self.offline:
            tasks.append(("s_downloads", self.s_downloads, ()))
        tasks += [("s_python", self.s_python, (get,)),
                  ("s_main", self.s_main, ("s_python", "s_files"))]
        final = ["s_main"]
        if o["mode"] == "gpu":
            tasks.append(("s_test", self.s_test, ("s_main",)))
            final.append("s_test")
        if o["lens"]:
            tasks.append(("s_lens", self.s_lens, ("s_python", "s_files")))
            final.append("s_lens")
        if decision:
            tasks.append(("s_oj_env", self.s_oj_env, ("s_python", "s_files")))
            deps = ["s_oj_env", "s_files"] + (["s_downloads"] if models and not self.offline else [])
            tasks.append(("s_oj_models", self.s_oj_models, tuple(deps)))
            final.append("s_oj_models")
        tasks += [("s_config", self.s_config, tuple(final)), ("s_shortcuts", self.s_shortcuts, ("s_config",))]
        if self.offline:
            tasks.append(("s_cleanup", self.s_cleanup, ("s_shortcuts",)))
        return tasks

    def _run_task(self, key, fn) -> None:
        self._local.key = key
        self.task.emit(key, "run", "")
        self._emit(f"--- {T(key)}")
        started = time.monotonic()
        try:
            fn()
        finally:
            self._emit(f"--- {T(key)}: {time.monotonic() - started:.0f} s")
            self._local.key = ""

    def run(self) -> None:
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        pool = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "reports").mkdir(exist_ok=True)
            self._logfile = (self.root / "reports" / "install.log").open("a", encoding="utf-8")
            self._emit(f"=== {APP} {VERSION} · {time.strftime('%Y-%m-%d %H:%M:%S')} · {json.dumps(self.o)}")
            tasks = self.plan()
            for key, _, _ in tasks:
                self.task.emit(key, "wait", "")
            done, running = set(), {}
            pool = ThreadPoolExecutor(self.WORKERS)
            started_all = time.monotonic()
            while len(done) < len(tasks):
                for key, fn, deps in tasks:
                    if key not in done and key not in running.values() and all(d in done for d in deps):
                        running[pool.submit(self._run_task, key, fn)] = key
                finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for future in finished:
                    key = running.pop(future)
                    exc = future.exception()
                    if exc is not None:
                        self.task.emit(key, "fail", str(exc)[:200])
                        self.cancel()                 # stop the remaining tasks
                        wait(list(running))
                        raise exc
                    done.add(key)
                    self.task.emit(key, "ok", "")
                    self.step.emit(len(done), len(tasks), T(key))
            self._emit(f"=== total {time.monotonic() - started_all:.0f} s")
            self.step.emit(len(tasks), len(tasks), T("done_title"))
            self.finished_ok.emit(self.warnings)
        except StepFailed as exc:
            self._emit(f"ERROR: {exc}")
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 — se muestra al usuario
            self._emit(f"ERROR: {type(exc).__name__}: {exc}")
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if pool:
                pool.shutdown(wait=False)
            if self._logfile:
                with self._lock:
                    self._logfile.close()
                    self._logfile = None

    def s_files(self) -> None:
        payload = resource("payload.zip")
        with zipfile.ZipFile(payload) as z:
            names = z.namelist()
            for n, name in enumerate(names):
                if self.cancelled:
                    raise StepFailed("cancelled")
                target = self.root / name
                # Upgrades preserve existing user configuration and sessions.
                if name in USER_DATA and target.exists():
                    continue
                if name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with z.open(name) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                except PermissionError as exc:
                    raise StepFailed(f"Could not write {target} (is QiroOCR currently open?)") from exc
                if n % 50 == 0:
                    self._detail(name)
        self._emit(f"{len(names)} files extracted")

    def s_unpack(self) -> None:
        import multivolumefile
        import py7zr
        dest = self.root / ".package"
        if (self.pkg / "manifest.json").exists():
            self._emit("offline bundle already unpacked")
            self._copy_packaged_uv()
            return
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        archive = Path(self.o["package"])
        self._emit(f"Unpacking {archive}.001...")
        with multivolumefile.MultiVolume(str(archive), mode="rb", ext_digits=3) as vol:
            with py7zr.SevenZipFile(vol, "r") as z:
                infos = [i for i in z.list() if not i.is_directory]
                total = sum(i.uncompressed for i in infos) or 1
                done = {"n": 0}

                class Progress(py7zr.callbacks.ExtractCallback):
                    def report_start_preparation(self): pass
                    def report_start(self, path, size): pass
                    def report_update(self, size): pass
                    def report_postprocess(self): pass
                    def report_warning(self, message): pass

                    def report_end(inner, path, wrote_bytes):
                        if self.cancelled:
                            raise StepFailed("cancelled")
                        done["n"] += int(wrote_bytes or 0)
                        self._detail(f"{done['n'] * 100 // total} %  ·  {Path(path).name}")
                z.extractall(path=dest, callback=Progress())
        if not (self.pkg / "manifest.json").exists():
            raise StepFailed("Offline bundle is incomplete or corrupted (missing manifest.json)")
        self._copy_packaged_uv()

    def _copy_packaged_uv(self) -> None:
        """Copy bundled uv.exe when present (installs wheels in parallel, much faster than pip)."""
        uv = self.pkg / "uv" / "uv.exe"
        if uv.exists() and not self._uv():
            (self.root / ".tools" / "uv").mkdir(parents=True, exist_ok=True)
            shutil.copy2(uv, self.root / ".tools" / "uv" / "uv.exe")

    def s_uv(self) -> None:
        uv = self.root / ".tools" / "uv" / "uv.exe"
        if uv.exists():
            self._emit("uv is already installed")
            return
        uv.parent.mkdir(parents=True, exist_ok=True)
        archive = uv.parent.parent / "uv.zip"
        self._download(UV_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(uv.parent)
        found = next(uv.parent.rglob("uv.exe"), None)
        if found is None:
            raise StepFailed("uv.exe was not found in the downloaded archive")
        if found != uv:
            for f in found.parent.iterdir():
                shutil.copy2(f, uv.parent / f.name)

    def _curl(self, url: str, dest: Path) -> None:
        """Download via Windows curl.exe so OS trust store root certificates can fetch on demand."""
        curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        if not curl.exists():
            raise StepFailed("Windows does not trust the download server certificate and curl.exe is missing. "
                             "Update Windows certificates or check your antivirus/proxy and retry.")
        self._emit(f"curl {url}")
        self.run_cmd([curl, "-L", "--fail", "--retry", "3", "-sS", "-A", f"{APP}-Setup/{VERSION}", "-o", dest, url],
                     f"download {dest.name}")

    def _download(self, url: str, dest: Path, report=None) -> None:
        try:
            self._download_urllib(url, dest, report)
        except urllib.error.URLError as exc:
            if not _cert_error(exc):
                raise
            self._emit(f"Certificate verification failed in Python ({exc.reason}); retrying with curl.exe")
            self._curl(url, dest)

    def _download_urllib(self, url: str, dest: Path, report=None) -> None:
        self._emit(f"GET {url}")
        req = urllib.request.Request(url, headers={"User-Agent": f"{APP}-Setup/{VERSION}"})
        last = 0.0
        with urllib.request.urlopen(req, timeout=60, context=ssl_context()) as resp, open(dest, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if self.cancelled:
                    raise StepFailed("cancelled")
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total and time.monotonic() - last > 0.3:
                    last = time.monotonic()
                    if report:
                        report(done, total)
                    else:
                        self._detail(f"{dest.name}: {done * 100 // total} %  ({done >> 20} / {total >> 20} MB)")
        if report and total:
            report(done, total)

    def s_python(self) -> None:
        if self.offline:
            target = self.root / ".runtime" / "cpython-3.11-windows-x86_64-none"
            if not (target / "python.exe").exists():
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(self.pkg / "python", target)
            self.python = target / "python.exe"
            self._emit(f"Python: {self.python}")
            return
        uv = self.root / ".tools" / "uv" / "uv.exe"
        # --no-bin avoids touching ~/.local/bin or the user PATH.
        self.run_cmd([uv, "python", "install", "--no-bin", "3.11"], "uv python install")
        found = self.run_cmd([uv, "python", "find", "--managed-python", "3.11"], "uv python find")
        path = Path(found.strip().splitlines()[-1].strip())
        if not path.exists():
            raise StepFailed(f"Python 3.11 not found ({path})")
        self.python = path
        self._emit(f"Python: {path}")

    def _venv(self, name: str) -> Path:
        py = self.root / name / "Scripts" / "python.exe"
        if py.exists():
            try:
                subprocess.run([str(py), "-c", "import sys"], check=True, capture_output=True,
                               timeout=60, creationflags=NO_WINDOW)
                return py
            except Exception:
                shutil.rmtree(self.root / name, ignore_errors=True)
        self.run_cmd([self.python, "-m", "venv", self.root / name], f"create {name}")
        if not self._uv():
            self.run_cmd([py, "-m", "pip", "install", "--upgrade", "pip"] + self._source("main"),
                         "upgrade pip")
        return py

    def _uv(self) -> Path | None:
        uv = self.root / ".tools" / "uv" / "uv.exe"
        return uv if uv.exists() else None

    def _pip(self, py: Path, args: list, what: str) -> None:
        """Install wheels via uv when available (parallel download and install)."""
        uv = self._uv()
        if uv is None:
            self.run_cmd([py, "-m", "pip", "install", "--progress-bar", "off", *args], what)
            return
        extra = ["--index-strategy", "unsafe-best-match"] if "--index-url" in [str(a) for a in args] else []
        self.run_cmd([uv, "pip", "install", "--python", py, *extra, *args], what)

    def _source(self, group: str) -> list:
        """Resolve wheel source: offline bundle folder when present, or PyPI."""
        local_dir = self.pkg / "wheels" / group
        if self.offline and local_dir.is_dir():
            return ["--no-index", "--find-links", str(local_dir)]
        return []

    def _previous_variant(self) -> str:
        try:
            return json.loads((self.root / "install.json").read_text(encoding="utf-8"))["options"].get("variant", "")
        except (OSError, ValueError, KeyError):
            return ""

    def s_main(self) -> None:
        py = self._venv("venv-gpu")   # launcher uses venv-gpu in both GPU and CPU modes
        variant = self.o["variant"]
        previous = self._previous_variant()
        if previous and previous != variant:
            # Uninstall prior PaddlePaddle wheel before switching CPU/GPU variants with same version.
            self.run_cmd([py, "-m", "pip", "uninstall", "-y", "paddlepaddle", "paddlepaddle-gpu"],
                         "uninstall previous variant")
        if self.offline and (self.pkg / "paddlex").exists():
            # Pre-seed bundled PaddleOCR models so the first run needs no model downloads.
            shutil.copytree(self.pkg / "paddlex", self.root / ".cache" / "paddlex" / "official_models",
                            dirs_exist_ok=True)
        index = []
        if not self.offline and VARIANTS[variant]["cu"]:
            index = ["--index-url", PADDLE_INDEX.format(VARIANTS[variant]["cu"]),
                     "--extra-index-url", "https://pypi.org/simple"]
        self._pip(py, [*index, *self._source("main"),
                      paddle_requirement(variant), *extra_requirements(variant),
                      "-r", self.root / "requirements.txt"],
                     "install PaddleOCR")
        if self.offline and (self.pkg / "onnx-ocr").exists():
            shutil.copytree(self.pkg / "onnx-ocr", self.root / "models" / "onnx-ocr", dirs_exist_ok=True)

    def s_test(self) -> None:
        py = self.root / "venv-gpu" / "Scripts" / "python.exe"
        code = ('from qiroocr.extraction.paddle_runner import OcrPool; p=OcrPool("gpu"); '
                'p._start(); print("STATUS", p.status); p.close()')
        try:
            out = self.run_cmd([py, "-c", code], "GPU self-test", timeout=900)
            if "STATUS" not in out or "'device': 'cpu'" in out:
                raise StepFailed("GPU did not respond")
        except StepFailed as exc:
            if self.cancelled:
                raise
            self._emit(f"GPU warning: {exc}")
            self.o["mode_effective"] = "cpu"
            self.warnings.append(T("w_gpu_test"))

    def s_lens(self) -> None:
        try:
            venv_name = "venv-lens-new" if (self.root / "venv-lens-new").exists() else "venv-lens"
            py = self._venv(venv_name)
            self._pip(py, [*self._source("lens"),
                          "-r", self.root / "requirements-lens.txt"], "install Lens")
        except StepFailed as exc:
            if self.cancelled:
                raise
            self.o["lens"] = False
            self.warnings.append(T("w_lens", exc))

    def s_downloads(self) -> None:
        """Download large archives in parallel with Python setup; setup_onejev unpacks them."""
        from concurrent.futures import ThreadPoolExecutor
        flavor = VARIANTS[self.o["variant"]]["llama"]
        tools = self.root / ".tools"
        tools.mkdir(parents=True, exist_ok=True)
        models = [m for m in self.models() if m != "custom"]
        jobs = []                                   # (url, destination)
        def llama(tag):
            names = [f"llama-{tag}-bin-win-{flavor}-x64.zip"]
            if flavor.startswith("cuda"):
                names.append(f"cudart-llama-bin-win-{flavor}-x64.zip")
            for name in names:
                if not (tools / name).exists():
                    jobs.append((f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}", tools / name))
        llama(LLAMA_TAG)
        for key in models:
            repo, folder, wanted = MODEL_FILES[key]
            for name in self._hf_files(repo, wanted):
                if not (self.root / folder / name).exists():
                    jobs.append((f"https://huggingface.co/{repo}/resolve/main/{name}", self.root / folder / name))
        seen, unique = set(), []
        for url, dest in jobs:
            if dest not in seen:
                seen.add(dest)
                unique.append((url, dest))
        progress = {dest.name: (0, 0) for _, dest in unique}

        def report(name, done, total):
            progress[name] = (done, total)
            got = sum(d for d, _ in progress.values())
            size = sum(t for _, t in progress.values()) or 1
            active = sum(1 for d, t in progress.values() if t and d < t)
            self._detail(f"{got * 100 // size} %  ·  {got >> 20} / {size >> 20} MB  ·  {active} file(s)")

        def fetch(job):
            self._local.key = "s_downloads"
            url, dest = job
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            self._download(url, part, lambda d, t: report(dest.name, d, t))
            part.replace(dest)                       # setup_onejev never observes partial files

        with ThreadPoolExecutor(3) as pool:
            for future in [pool.submit(fetch, job) for job in unique]:
                future.result()
        self._emit(f"{len(unique)} files downloaded")

    def _hf_files(self, repo: str, patterns: tuple) -> list:
        """List files in a Hugging Face repo ending with any suffix in ``patterns``."""
        url = f"https://huggingface.co/api/models/{repo}/tree/main"
        req = urllib.request.Request(url, headers={"User-Agent": f"{APP}-Setup/{VERSION}"})
        try:
            with urllib.request.urlopen(req, timeout=60, context=ssl_context()) as resp:
                listing = json.load(resp)
        except urllib.error.URLError as exc:
            if not _cert_error(exc):
                raise
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "tree.json"
                self._curl(url, path)
                listing = json.loads(path.read_text(encoding="utf-8"))
        files = [f["path"] for f in listing if f.get("type") == "file"]
        return [f for f in files if any(f.endswith(p) for p in patterns)]

    def s_oj_env(self) -> None:
        models = self.models()
        has_local_oj = self.offline and (self.pkg / "wheels" / "onejev").is_dir()
        try:
            py = self._venv("venv-onejev")
            if models:
                # Install zip archive directly rather than git+https so target needs no Git.
                target = "qev" if has_local_oj else f"qev @ {QEV_URL}"
                self._pip(py, [*self._source("onejev"), target], "install qev")
            else:
                self._pip(py, [*self._source("onejev"), "huggingface_hub"], "install huggingface_hub")
        except StepFailed as exc:
            if self.cancelled:
                raise
            self.o["onejev_failed"] = str(exc)

    def s_oj_models(self) -> None:
        if self.o.get("onejev_failed"):
            self.warnings.append(T("w_onejev", self.o["onejev_failed"]))
            self.o["onejev"] = "none"
            self.o["models"] = []
            return
        models = [m for m in self.models() if m != "custom"]
        if not models:
            return
        flavor = VARIANTS[self.o["variant"]]["llama"]
        py = self.root / "venv-onejev" / "Scripts" / "python.exe"
        args = [py, self.root / "scripts" / "setup_onejev.py", "--models", ",".join(models), "--llama", flavor]
        if self.offline and (self.pkg / "llama").is_dir():
            args += ["--llama-archives", self.pkg / "llama"]
            packaged = self.pkg / "models" / "onejev-0.8b"
            if packaged.exists():
                # Copy any missing files (Q8, Q4, mmproj, tokenizer) even if another quant exists.
                shutil.copytree(packaged, self.root / "models" / "onejev-0.8b", dirs_exist_ok=True)
                if set(models) <= {"0.8b", "0.8b-q4"}:
                    args += ["--skip-models"]
        try:
            self.run_cmd(args, "prepare optional decision models")
        except StepFailed as exc:
            if self.cancelled:
                raise
            self.warnings.append(T("w_onejev", exc))
            self.o["onejev"] = "none"
            self.o["models"] = []

    def s_cleanup(self) -> None:
        shutil.rmtree(self.root / ".package", ignore_errors=True)
        shutil.rmtree(self.root / ".paquete", ignore_errors=True)

    def s_config(self) -> None:
        o = self.o
        mode = o.get("mode_effective", o["mode"])
        d_raw = o.get("default_model") or (o["onejev"] if o["onejev"] not in ("none", "qirojudge", "") else "")
        settings = {
            "language": LANG["code"],
            "device": mode,
            "lens": bool(o["lens"]),
            "onejev": o["onejev"],
            "default_model": "" if d_raw in ("", "none", "qirojudge") else d_raw,
            "models": self.models(),
            "laptop": laptop(o["variant"]),
            "ocr_lang": o["ocr_lang"],
            "write_ass": o["write_ass"], "write_srt": o["write_srt"],
            "save_in_video_dir": o["save_in_video_dir"], "output_dir": o["output_dir"],
            "autosave": o["autosave"],
            "presets": bundled_presets() if o["presets"] else None,
        }
        tmp = self.root / "reports" / "install-settings.json"
        tmp.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
        script = r'''
import json, sys
from pathlib import Path
from qiroocr.config import AppConfig, CONFIG_PATH
s = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
AppConfig.load().save()                      # creates full config.json (or migrates existing)
raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
raw.setdefault("ui", {})["language"] = s["language"]
g = raw.setdefault("global", {})
g["device"] = s["device"]; g["use_gpu"] = s["device"] == "gpu"; g["lang"] = s["ocr_lang"]
raw.setdefault("lens", {})["enabled"] = s["lens"]
v = raw.setdefault("validation", {})
d = s.get("default_model") or ""
if not d:
    v["enabled"] = True
    v["backend"] = "qirojudge"
elif d == "custom":
    v["enabled"] = False
    v["backend"] = "custom"
else:
    v["enabled"] = True
    v["backend"] = "onejev"
    v["model"] = "0.8b" if d.startswith("0.8b") else "4b"
    v["quantization"] = {"4b-q6": "Q6_K", "0.8b-q4": "Q4_K_M"}.get(d, "Q8_0")
    if d == "0.8b-q4":
        v["simple_samples"] = 2; v["skip_confident"] = True; v["device"] = "auto"
if d and d != "custom":
    v["auto_start"] = True
if d and s.get("laptop") and d == "0.8b":
    # Without CUDA: Q4 model (~35% faster), 2 samples for clear lines, GPU (Vulkan) or CPU auto.
    v["quantization"] = "Q4_K_M"
    v["simple_samples"] = 2
    v["skip_confident"] = True
    v["device"] = "auto"
out = raw.setdefault("output", {})
out["write_ass"] = s["write_ass"]; out["write_srt"] = s["write_srt"]
out["save_in_video_dir"] = s["save_in_video_dir"]; out["output_dir"] = s["output_dir"]
out["autosave_session"] = s["autosave"]
p = s.get("presets")
if p and p.get("presets"):
    have = {x.get("id") for x in raw.get("presets", [])}
    raw.setdefault("presets", []).extend(x for x in p["presets"] if x.get("id") not in have)
    if not raw.get("active_preset_id"):
        raw["active_preset_id"] = p.get("active_preset_id")
CONFIG_PATH.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
print("config ok")
'''
        py = self.root / "venv-gpu" / "Scripts" / "python.exe"
        self.run_cmd([py, "-c", script, tmp], "write configuration")

    def s_shortcuts(self) -> None:
        exe = self.root / f"{APP}.exe"
        icon = self.root / "src" / "qiroocr" / "assets" / "qiroocr.ico"
        if not icon.exists():
            icon = exe
        # Uninstaller: a copy of this setup executable, replacing any legacy Spanish name.
        uninstaller = self.root / "Uninstall QiroOCR.exe"
        legacy_uninstaller = self.root / "Desinstalar QiroOCR.exe"
        if legacy_uninstaller.exists():
            try:
                legacy_uninstaller.unlink(missing_ok=True)
            except OSError:
                pass
        if getattr(sys, "frozen", False):
            try:
                shutil.copy2(sys.executable, uninstaller)
            except OSError as exc:
                self._emit(f"Warning: could not copy uninstaller ({exc})")
        paths = shortcut_paths()
        try:
            (paths["menu_dir"] / f"Desinstalar {APP}.lnk").unlink(missing_ok=True)
            if self.o["desktop"]:
                make_shortcut(paths["desktop"], exe, self.root, icon)
            if self.o["startmenu"]:
                make_shortcut(paths["menu_dir"] / f"{APP}.lnk", exe, self.root, icon)
                if uninstaller.exists():
                    make_shortcut(paths["menu_dir"] / f"Uninstall {APP}.lnk", uninstaller,
                                  self.root, icon, "--uninstall")
        except Exception as exc:  # noqa: BLE001
            self._emit(f"Shortcut warning: {exc}")
        try:
            register_uninstall(self.root, self.o.get("size_gb", 6))
        except OSError as exc:
            self._emit(f"Registry warning: {exc}")
        (self.root / "install.json").write_text(json.dumps({
            "version": VERSION, "installed": time.strftime("%Y-%m-%d %H:%M:%S"),
            "options": {k: v for k, v in self.o.items() if k != "dir"}}, indent=2), encoding="utf-8")


# ── Asistente ──────────────────────────────────────────────────────────────────
STYLE = """
QWizard, QWizardPage, QWidget { background: #10141c; color: #e6e9ef; font-size: 10pt; }
QLabel#Title { font-size: 20pt; font-weight: 600; }
QLabel#Hint { color: #9aa3b2; }
QLabel#Warn { color: #f2b84b; }
QLabel#Card { background: #182030; border: 1px solid #263248; border-radius: 8px; padding: 10px; }
QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser {
    background: #0b0f16; border: 1px solid #2a3446; border-radius: 6px; padding: 5px; }
QPushButton { background: #1d2636; border: 1px solid #2f3b52; border-radius: 6px; padding: 6px 16px; }
QPushButton:hover { background: #26324a; }
QPushButton:disabled { color: #5d6678; }
QRadioButton, QCheckBox { spacing: 8px; padding: 3px 0; }
QRadioButton::indicator, QCheckBox::indicator { width: 14px; height: 14px; border: 2px solid #5b6a86;
    background: #0b0f16; }
QRadioButton::indicator { border-radius: 9px; }
QCheckBox::indicator { border-radius: 4px; }
QRadioButton::indicator:checked, QCheckBox::indicator:checked { background: #2fbf71; border-color: #2fbf71; }
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled { border-color: #333b4a; }
QRadioButton:disabled, QCheckBox:disabled { color: #5d6678; }
QLabel#Step { color: #6f7a8e; padding: 5px 6px; }
QLabel#StepOn { color: #ffffff; font-weight: 600; padding: 5px 6px; border-left: 3px solid #2fbf71; }
QLabel#StepDone { color: #2fbf71; padding: 5px 6px; }
QFrame#Side { background: #0b0f16; border-right: 1px solid #222b3a; }
QProgressBar { background: #0b0f16; border: 1px solid #2a3446; border-radius: 6px; height: 18px;
    text-align: center; }
QProgressBar::chunk { background: #2fbf71; border-radius: 5px; }
"""


def hint(text: str, name: str = "Hint") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName(name)
    lbl.setWordWrap(True)
    return lbl


class Page(QWizardPage):
    def __init__(self, title_key: str, sub_key: str):
        super().__init__()
        self._keys = (title_key, sub_key)
        self.lay = QVBoxLayout(self)
        self.lay.setSpacing(10)

    def initializePage(self) -> None:
        self.setTitle(T(self._keys[0]))
        self.setSubTitle(T(self._keys[1]))


class WelcomePage(Page):
    def __init__(self, wiz):
        super().__init__("welcome_title", "welcome_sub")
        self.wiz = wiz
        top = QHBoxLayout()
        logo = QLabel()
        pix = QPixmap(str(resource("qiroocr.png")))
        if not pix.isNull():
            logo.setPixmap(pix.scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio,
                                      Qt.TransformationMode.SmoothTransformation))
        top.addWidget(logo)
        name = QLabel(f"{APP}  {VERSION}")
        name.setObjectName("Title")
        top.addWidget(name, 1)
        self.lay.addLayout(top)
        self.body = hint("")
        self.lay.addWidget(self.body)
        row = QHBoxLayout()
        self.lang_lbl = QLabel()
        row.addWidget(self.lang_lbl)
        self.lang = QComboBox()
        self.lang.addItem("English", "en")
        self.lang.addItem("Español", "es")
        self.lang.currentIndexChanged.connect(self._lang_changed)
        row.addWidget(self.lang)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.lay.addStretch(1)

    def initializePage(self) -> None:
        super().initializePage()
        self.body.setText(T("welcome_body"))
        self.lang_lbl.setText(T("lang_label"))

    def _lang_changed(self) -> None:
        LANG["code"] = self.lang.currentData()
        self.initializePage()
        self.wiz.retranslate()


class LicensePage(Page):
    def __init__(self):
        super().__init__("license_title", "license_sub")
        self.text = QTextBrowser()
        parts: list[str] = []
        for fname in ("LICENSE", "THIRD-PARTY-NOTICES.txt"):
            p = resource(fname)
            if p.exists():
                parts.append(p.read_text(encoding="utf-8", errors="replace").strip())
        self.text.setPlainText(("\n\n" + "=" * 72 + "\n\n").join(parts))
        self.lay.addWidget(self.text, 1)
        self.ok = QCheckBox()
        self.ok.toggled.connect(self.completeChanged)
        self.lay.addWidget(self.ok)

    def initializePage(self) -> None:
        super().initializePage()
        self.ok.setText(T("license_ok"))

    def isComplete(self) -> bool:
        return self.ok.isChecked()


class FolderPage(Page):
    def __init__(self):
        super().__init__("folder_title", "folder_sub")
        row = QHBoxLayout()
        self.path = QLineEdit(str(default_dir()))
        self.path.textChanged.connect(self._check)
        row.addWidget(self.path, 1)
        self.browse = QPushButton()
        self.browse.clicked.connect(self._browse)
        row.addWidget(self.browse)
        self.lay.addLayout(row)
        self.free = hint("")
        self.warn = hint("", "Warn")
        self.info = hint("")
        for w in (self.free, self.warn, self.info):
            self.lay.addWidget(w)
        self.lay.addStretch(1)

    def initializePage(self) -> None:
        super().initializePage()
        self.browse.setText(T("browse"))
        self._check()

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, T("folder_title"), self.path.text())
        if chosen:
            p = Path(chosen)
            self.path.setText(str(p if p.name.lower() == APP.lower() else p / APP))

    def _check(self) -> None:
        p = Path(self.path.text().strip() or ".")
        self.free.setText(T("free", free_gb(p)))
        text = self.path.text().strip()
        warns = []
        if not text.isascii():
            warns.append(T("non_ascii"))
        if len(text) > 60:
            warns.append(T("too_long", len(text)))
        self.warn.setText("\n".join(warns))
        self.info.setText(T("existing") if (p / "src" / "qiroocr").exists() else "")
        self.completeChanged.emit()

    def isComplete(self) -> bool:
        text = self.path.text().strip()
        return bool(text) and Path(text).is_absolute() and len(text) <= 60


class HardwarePage(Page):
    ORDER = ("nvidia-cuda-12.9", "nvidia-cuda-12.6", "nvidia-cuda-11.8", "vulkan", "cpu")

    def __init__(self, gpu):
        super().__init__("hw_title", "hw_sub")
        self.gpu = gpu
        self.packages = find_packages()
        self.recommended = recommend_variant(gpu)
        self.card = hint("")
        self.card.setObjectName("Card")
        self.lay.addWidget(self.card)
        self.group = QButtonGroup(self)
        self.btns, self.descs = {}, {}
        for i, key in enumerate(self.ORDER):
            btn, desc = QRadioButton(), hint("")
            desc.setContentsMargins(26, 0, 0, 4)
            self.group.addButton(btn, i)
            self.btns[key], self.descs[key] = btn, desc
            self.lay.addWidget(btn)
            self.lay.addWidget(desc)
        self.note = hint("")
        self.warn = hint("", "Warn")
        self.lay.addWidget(self.note)
        self.lay.addWidget(self.warn)
        self.lay.addStretch(1)
        self.group.idToggled.connect(lambda *_: self._update_note())
        preferred = own_variant() or (next(iter(self.packages)) if len(self.packages) == 1 else None)
        start = preferred if preferred and self._usable(preferred) else self.recommended
        self.btns[start].setChecked(True)

    def _usable(self, key: str) -> bool:
        need = VARIANTS[key]["driver"]
        return not need or bool(self.gpu)

    def initializePage(self) -> None:
        super().initializePage()
        g = self.gpu
        self.card.setText(T("gpu_found", g["name"], g["vram"], g["driver"]) if g else T("gpu_none"))
        major = driver_major(g["driver"]) if g else 0
        for key in self.ORDER:
            tags = []
            if key == self.recommended:
                tags.append(T("recommended"))
            if key in self.packages:
                tags.append(T("offline_pkg"))
            need = VARIANTS[key]["driver"]
            if need and not g:
                tags.append(T("needs_nvidia"))
            elif need and major and major < need:
                tags.append(T("driver_low", g["driver"]))
            self.btns[key].setText(T("v_" + key) + (f"   ·   {' · '.join(tags)}" if tags else ""))
            self.btns[key].setEnabled(self._usable(key))
            kind = "vd_gpu" if VARIANTS[key]["ocr"] == "gpu" else ("vd_vulkan" if key == "vulkan" else "vd_cpu")
            self.descs[key].setText(T(kind))
        self._update_note()

    def _update_note(self) -> None:
        key = self.variant()
        pkg = self.packages.get(key)
        self.note.setText(T("offline_note", pkg.name + ".001…") if pkg else T("online_note"))
        g = self.gpu
        need = VARIANTS[key]["driver"]
        self.warn.setText(T("driver_old", g["driver"]) if g and need and driver_major(g["driver"]) < need else "")

    def variant(self) -> str:
        i = self.group.checkedId()
        return self.ORDER[i] if i >= 0 else self.recommended

    def mode(self) -> str:
        return VARIANTS[self.variant()]["ocr"]


class ComponentsPage(Page):
    OJ = MODEL_KEYS
    LABEL = {"0.8b": "oj_08", "0.8b-q4": "oj_08q4", "4b-q8": "oj_4q8", "4b-q6": "oj_4q6", "custom": "oj_custom"}

    def __init__(self, wiz, gpu):
        super().__init__("comp_title", "comp_sub")
        self.wiz, self.gpu = wiz, gpu
        self.qj_title = QLabel()
        self.qj_title.setStyleSheet("font-weight: 600; color: #2fbf71;")
        self.lay.addWidget(self.qj_title)
        self.qj_d = hint("")
        self.qj_d.setContentsMargins(16, 0, 0, 8)
        self.lay.addWidget(self.qj_d)
        self.lens = QCheckBox()
        self.lens.setChecked(True)
        self.lay.addWidget(self.lens)
        self.lens_d = hint("")
        self.lens_d.setContentsMargins(26, 0, 0, 8)
        self.lay.addWidget(self.lens_d)
        self.oj_title = QLabel()
        self.oj_title.setStyleSheet("font-weight: 600;")
        self.lay.addWidget(self.oj_title)
        self.oj_d = hint("")
        self.lay.addWidget(self.oj_d)
        # Optional on-demand models + default validator selector (QiroJudge by default).
        self.oj_btns = {}
        for key in self.OJ:
            btn = QCheckBox()
            btn.setContentsMargins(16, 0, 0, 0)
            btn.toggled.connect(lambda *_: self._models_changed())
            self.oj_btns[key] = btn
            self.lay.addWidget(btn)
        row = QHBoxLayout()
        self.default_lbl = QLabel()
        self.default_combo = QComboBox()
        self.default_combo.currentIndexChanged.connect(lambda *_: self._vram())
        row.addWidget(self.default_lbl)
        row.addWidget(self.default_combo, 1)
        self.lay.addLayout(row)
        self.oj_warn = hint("", "Warn")
        self.lay.addWidget(self.oj_warn)
        info = bundled_presets()
        self.presets = QCheckBox()
        self.presets.setChecked(bool(info.get("presets")))
        self.presets.setVisible(bool(info.get("presets")))
        self._preset_names = [p.get("name", "?") for p in info.get("presets", [])]
        self.lay.addSpacing(6)
        self.lay.addWidget(self.presets)
        self.lay.addStretch(1)

    def initializePage(self) -> None:
        super().initializePage()
        self.qj_title.setText("✓  " + T("qirojudge"))
        self.qj_d.setText(T("qirojudge_d"))
        self.lens.setText(T("lens"))
        self.lens_d.setText(T("lens_d"))
        self.oj_title.setText(T("onejev"))
        self.oj_d.setText(T("onejev_d"))
        for key, btn in self.oj_btns.items():
            btn.setText(T(self.LABEL[key]))
            btn.setEnabled(True)
        self.default_lbl.setText(T("oj_default"))
        variant = self.wiz.hw.variant()
        if variant != getattr(self, "_variant_seen", None):
            # Default: check no optional model (QiroJudge Vision ONNX is primary).
            previous = {}
            try:        # restore previously selected optional models on reinstall
                previous = json.loads((Path(self.wiz.folder.path.text().strip()) / "install.json")
                                      .read_text(encoding="utf-8"))["options"]
            except (OSError, ValueError, KeyError):
                pass
            wanted = [m for m in (previous.get("models") or []) if m in self.oj_btns]
            for key, btn in self.oj_btns.items():
                btn.setChecked(key in wanted)
            self._models_changed()
            index = self.default_combo.findData(previous.get("default_model") or "")
            if index >= 0:
                self.default_combo.setCurrentIndex(index)
            self._variant_seen = variant
        names = ", ".join(self._preset_names[:4]) + ("…" if len(self._preset_names) > 4 else "")
        self.presets.setText(T("presets", len(self._preset_names), names))
        self._models_changed()

    def _models_changed(self) -> None:
        current = self.default_combo.currentData()
        self.default_combo.blockSignals(True)
        self.default_combo.clear()
        self.default_combo.addItem(T("oj_none"), "")
        for key in self.models():
            self.default_combo.addItem(MODEL_NAMES[key] if key != "custom" else T("oj_custom").split(" (")[0], key)
        index = self.default_combo.findData(current)
        self.default_combo.setCurrentIndex(index if index >= 0 else 0)
        self.default_combo.blockSignals(False)
        self.default_combo.setEnabled(self.default_combo.count() > 1)
        self._vram()

    def models(self) -> list:
        return [key for key, btn in self.oj_btns.items() if btn.isChecked()]

    def default_model(self) -> str:
        return self.default_combo.currentData() or ""

    def _vram(self) -> None:
        vram = (self.gpu or {}).get("vram", 0)
        chosen = set(self.models())
        big = bool(chosen & {"4b-q8", "4b-q6"})
        warns = []
        if self.wiz.hw.variant() == "cpu" and chosen:
            warns.append(T("oj_cpu"))
        if big and vram and vram < 8:
            warns.append(T("oj_vram", vram))
        if chosen - {"0.8b", "0.8b-q4", "custom"} and self.wiz.hw.variant() in self.wiz.hw.packages:
            warns.append(T("big_online"))
        self.oj_warn.setText("\n".join(warns))

    def onejev(self) -> str:
        """Compatibility helper returning default model key or 'none'."""
        return self.default_model() or "none"


class PrefsPage(Page):
    LANGS = (("ch", "中文 / Chino", "中文 / Chinese"), ("en", "Inglés", "English"),
             ("japan", "Japonés", "Japanese"), ("korean", "Coreano", "Korean"))

    def __init__(self):
        super().__init__("prefs_title", "prefs_sub")
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.l_lang, self.l_fmt, self.l_where = QLabel(), QLabel(), QLabel()
        self.ocr_lang = QComboBox()
        grid.addWidget(self.l_lang, 0, 0)
        grid.addWidget(self.ocr_lang, 0, 1)
        fmt = QHBoxLayout()
        self.ass, self.srt = QCheckBox(".ass"), QCheckBox(".srt")
        self.ass.setChecked(True)
        self.srt.setChecked(True)
        fmt.addWidget(self.ass)
        fmt.addWidget(self.srt)
        fmt.addStretch(1)
        grid.addWidget(self.l_fmt, 1, 0)
        grid.addLayout(fmt, 1, 1)
        self.by_video, self.in_folder = QRadioButton(), QRadioButton()
        self.by_video.setChecked(True)
        grid.addWidget(self.l_where, 2, 0)
        grid.addWidget(self.by_video, 2, 1)
        row = QHBoxLayout()
        row.addWidget(self.in_folder)
        self.folder = QLineEdit(str(Path.home() / "Videos" / "Subtitulos"))
        self.folder.setEnabled(False)
        self.in_folder.toggled.connect(self.folder.setEnabled)
        row.addWidget(self.folder, 1)
        grid.addLayout(row, 3, 1)
        self.lay.addLayout(grid)
        self.lay.addSpacing(8)
        self.autosave, self.desktop, self.menu = QCheckBox(), QCheckBox(), QCheckBox()
        for cb in (self.autosave, self.desktop, self.menu):
            cb.setChecked(True)
            self.lay.addWidget(cb)
        self.lay.addStretch(1)
        self.ass.toggled.connect(self.completeChanged)
        self.srt.toggled.connect(self.completeChanged)

    def initializePage(self) -> None:
        super().initializePage()
        current = self.ocr_lang.currentData() or "ch"
        self.ocr_lang.clear()
        for code, es, en in self.LANGS:
            self.ocr_lang.addItem(en if LANG["code"] == "en" else es, code)
        self.ocr_lang.setCurrentIndex(max(0, self.ocr_lang.findData(current)))
        self.l_lang.setText(T("ocr_lang"))
        self.l_fmt.setText(T("formats"))
        self.l_where.setText(T("save_where"))
        self.by_video.setText(T("save_video"))
        self.in_folder.setText(T("save_folder"))
        self.autosave.setText(T("autosave"))
        self.desktop.setText(T("desktop"))
        self.menu.setText(T("startmenu"))

    def isComplete(self) -> bool:
        return self.ass.isChecked() or self.srt.isChecked()


class SummaryPage(Page):
    def __init__(self, wiz):
        super().__init__("summary_title", "summary_sub")
        self.wiz = wiz
        self.text = QTextBrowser()
        self.lay.addWidget(self.text, 1)
        self.warn = hint("", "Warn")
        self.lay.addWidget(self.warn)

    def initializePage(self) -> None:
        super().initializePage()
        o = self.wiz.options()
        yes, no = T("yes"), T("no")
        names = [MODEL_NAMES[m] if m != "custom" else T("oj_custom").split(" (")[0] for m in o["models"]]
        default = o["default_model"]
        if not names:
            val_summary = T("oj_none")
        elif not default:
            val_summary = f"{T('oj_none')} ★ · " + ", ".join(names)
        else:
            val_summary = ", ".join(n + (" ★" if m == default else "") for m, n in zip(o["models"], names))
        fmts = " + ".join(f for f, on in ((".ass", o["write_ass"]), (".srt", o["write_srt"])) if on)
        where = T("save_video") if o["save_in_video_dir"] else o["output_dir"]
        rows = [
            (T("sum_folder"), o["dir"]),
            (T("sum_mode"), T("v_" + o["variant"]) + "<br>" +
             (T("offline_note", Path(o["package"]).name + ".001…") if o["package"] else T("online_note"))),
            (T("sum_comp"), f"Google Lens: {yes if o['lens'] else no}<br>{T('sum_val')}: {val_summary}"),
            (T("sum_prefs"), f"{T('lang_label')} {'English' if LANG['code'] == 'en' else 'Español'}<br>"
                             f"{T('ocr_lang')} {self.wiz.prefs.ocr_lang.currentText()}<br>{T('formats')} {fmts}<br>"
                             f"{T('save_where')} {where}"),
            (T("sum_space"), f"≈ {o['size_gb']} GB"),
        ]
        html = "<table cellspacing=8>" + "".join(
            f"<tr><td valign=top><b>{k}</b></td><td>{v}</td></tr>" for k, v in rows) + "</table>"
        self.text.setHtml(html)
        free = free_gb(Path(o["dir"]))
        self.warn.setText(T("yes_space", o["size_gb"], free) if free and free < o["size_gb"] else "")
        self.wiz.setButtonText(QWizard.WizardButton.NextButton, T("install_btn"))

    def cleanupPage(self) -> None:
        self.wiz.retranslate()


class WorkPage(Page):
    def __init__(self, wiz):
        super().__init__("work_title", "work_sub")
        self.wiz = wiz
        self.done = False
        self.result: tuple = ()
        self.stage = QLabel()
        self.stage.setStyleSheet("font-size: 12pt; font-weight: 600;")
        self.lay.addWidget(self.stage)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.lay.addWidget(self.bar)
        self.detail = hint("")
        self.lay.addWidget(self.detail)
        # One row per task so concurrent tasks remain visible together.
        self.rows_box = QWidget()
        self.rows = QGridLayout(self.rows_box)
        self.rows.setContentsMargins(0, 4, 0, 4)
        self.rows.setColumnStretch(2, 1)
        self.lay.addWidget(self.rows_box)
        self._rows: dict = {}
        self.toggle = QPushButton()
        self.toggle.setCheckable(True)
        self.lay.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.logview = QPlainTextEdit()
        self.logview.setReadOnly(True)
        self.logview.setMaximumBlockCount(4000)
        self.logview.setFont(QFont("Consolas", 9))
        self.logview.setVisible(False)
        self.toggle.toggled.connect(self.logview.setVisible)
        self.lay.addWidget(self.logview, 1)
        self.lay.addStretch(0)
        self.worker: Installer | None = None

    def initializePage(self) -> None:
        super().initializePage()
        self.toggle.setText(T("show_log"))
        self.wiz.button(QWizard.WizardButton.BackButton).setEnabled(False)
        opts = self.wiz.options()
        self.worker = Installer(opts)
        self.worker.log.connect(self.logview.appendPlainText)
        self.worker.step.connect(self._step)
        self.worker.task.connect(self._task)
        self.worker.finished_ok.connect(self._ok)
        self.worker.failed.connect(self._fail)
        self.worker.start()

    ICONS = {"wait": "⏳", "run": "⚙", "ok": "✓", "skip": "–", "fail": "✗"}

    def _task(self, key: str, state: str, detail: str) -> None:
        if key not in self._rows:
            row = len(self._rows)
            icon, name, info = QLabel(), QLabel(T(key)), hint("")
            info.setMinimumWidth(10)
            for col, widget in enumerate((icon, name, info)):
                self.rows.addWidget(widget, row, col)
            self._rows[key] = (icon, name, info)
        icon, name, info = self._rows[key]
        icon.setText(self.ICONS.get(state, ""))
        name.setStyleSheet("font-weight: 600;" if state == "run" else "color: #9aa3b2;" if state == "wait" else "")
        if state == "run":
            text = detail
        else:
            text = detail if state == "fail" else T("t_" + state) if state in ("wait", "ok", "skip") else ""
        info.setText(text[:90])
        running = [T(k) for k, (i, _, _) in self._rows.items() if i.text() == self.ICONS["run"]]
        if running:
            self.detail.setText(" · ".join(running))

    def _step(self, i: int, total: int, title: str) -> None:
        self.stage.setText(f"{min(i, total)} / {total} · {title}" if i < total else title)
        self.bar.setValue(int(1000 * i / max(1, total)))

    def _ok(self, warnings: list) -> None:
        self.done, self.result = True, ("ok", warnings)
        self.bar.setValue(1000)
        self.completeChanged.emit()
        self.wiz.next()

    def _fail(self, message: str) -> None:
        self.done, self.result = True, ("fail", message)
        self.completeChanged.emit()
        self.wiz.next()

    def isComplete(self) -> bool:
        return self.done


class DonePage(Page):
    def __init__(self, wiz):
        super().__init__("done_title", "done_title")
        self.wiz = wiz
        self.msg = hint("")
        self.msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lay.addWidget(self.msg)
        self.launch = QCheckBox()
        self.launch.setChecked(True)
        self.lay.addWidget(self.launch)
        self.lay.addStretch(1)
        self.setFinalPage(True)

    def initializePage(self) -> None:
        super().initializePage()
        kind, data = self.wiz.work.result or ("fail", "?")
        self.setSubTitle("")
        if kind == "ok":
            text = T("done_ok") if not data else T("done_warn") + "\n\n• " + "\n• ".join(data)
            self.launch.setText(T("launch"))
            self.launch.setVisible(True)
        else:
            text = T("done_fail", data)
            self.launch.setVisible(False)
            self.launch.setChecked(False)
        self.msg.setText(text + f"\n\n{Path(self.wiz.options()['dir']) / 'reports' / 'install.log'}")
        self.wiz.button(QWizard.WizardButton.BackButton).setEnabled(False)
        self.wiz.button(QWizard.WizardButton.CancelButton).setEnabled(False)


class SetupWizard(QWizard):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(T("title"))
        icon = resource("qiroocr.ico")
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnLastPage, True)
        self.setOption(QWizard.WizardOption.NoCancelButtonOnLastPage, True)
        self.resize(940, 640)
        self.gpu = detect_gpu()
        self.welcome = WelcomePage(self)
        self.license = LicensePage()
        self.folder = FolderPage()
        self.hw = HardwarePage(self.gpu)
        self.comp = ComponentsPage(self, self.gpu)
        self.prefs = PrefsPage()
        self.summary = SummaryPage(self)
        self.work = WorkPage(self)
        self.done_page = DonePage(self)
        for page in (self.welcome, self.license, self.folder, self.hw, self.comp, self.prefs,
                     self.summary, self.work, self.done_page):
            self.addPage(page)
        # Step list on the left showing progress and remaining steps.
        # Parent + reference: PySide6 6.12 setSideWidget() does not take ownership, so a
        # parentless local frame is garbage-collected and the wizard crashes on show.
        side = QFrame(self)
        self._side = side
        side.setObjectName("Side")
        side.setFixedWidth(200)
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(10, 16, 6, 10)
        self._steps = []
        for _ in self.STEP_KEYS:
            lbl = QLabel()
            side_lay.addWidget(lbl)
            self._steps.append(lbl)
        side_lay.addStretch(1)
        self.setSideWidget(side)
        self.currentIdChanged.connect(lambda *_: self._paint_steps())
        self.retranslate()

    STEP_KEYS = ("welcome_title", "license_title", "folder_title", "hw_title", "comp_title",
                 "prefs_title", "summary_title", "work_title", "done_title")

    def _paint_steps(self) -> None:
        current = max(0, self.currentId())
        last = len(self.STEP_KEYS) - 1
        for i, (lbl, key) in enumerate(zip(self._steps, self.STEP_KEYS)):
            done = i < current or (i == last and current == last)
            lbl.setText(("\u2713  " if done else f"{i + 1}.  ") + T(key))
            lbl.setObjectName("StepDone" if done else "StepOn" if i == current else "Step")
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

    def retranslate(self) -> None:
        self.setWindowTitle(T("title"))
        if getattr(self, "_steps", None):
            self._paint_steps()
        es = LANG["code"] != "en"
        for btn, (a, b) in ((QWizard.WizardButton.BackButton, ("< Atrás", "< Back")),
                            (QWizard.WizardButton.NextButton, ("Siguiente >", "Next >")),
                            (QWizard.WizardButton.CancelButton, ("Cancelar", "Cancel")),
                            (QWizard.WizardButton.FinishButton, ("Finalizar", "Finish"))):
            self.setButtonText(btn, a if es else b)

    def options(self) -> dict:
        mode = self.hw.mode()
        variant = self.hw.variant()
        models = self.comp.models()
        default = self.comp.default_model()
        oj = default or "none"
        package = self.hw.packages.get(variant)
        lens = self.comp.lens.isChecked()
        size = SIZE["base"] + SIZE["python"] + SIZE[mode] + (SIZE["lens"] if lens else 0)
        if package:
            size += 4.0           # paquete descomprimido temporalmente
        if models:
            size += SIZE["onejev_env"] + SIZE["llama"] + sum(SIZE[m] for m in models if m in SIZE)
            if "0.8b" in models and "0.8b-q4" in models:
                size -= 0.3       # Q8 and Q4 share the vision projector
        return {
            "dir": self.folder.path.text().strip(), "mode": mode, "lens": lens, "onejev": oj,
            "models": models, "default_model": default,
            "variant": variant, "package": str(package) if package else "",
            "presets": self.comp.presets.isChecked(), "ocr_lang": self.prefs.ocr_lang.currentData() or "ch",
            "write_ass": self.prefs.ass.isChecked(), "write_srt": self.prefs.srt.isChecked(),
            "save_in_video_dir": self.prefs.by_video.isChecked(),
            "output_dir": "" if self.prefs.by_video.isChecked() else self.prefs.folder.text().strip(),
            "autosave": self.prefs.autosave.isChecked(), "desktop": self.prefs.desktop.isChecked(),
            "startmenu": self.prefs.menu.isChecked(), "size_gb": round(size, 1),
        }

    def validateCurrentPage(self) -> bool:
        if self.currentPage() is self.summary:
            # Restore "Next" instead of "Install" on remaining pages.
            self.retranslate()
        return super().validateCurrentPage()

    def reject(self) -> None:
        worker = self.work.worker
        if worker and worker.isRunning():
            if QMessageBox.question(self, APP, T("cancel_q")) != QMessageBox.StandardButton.Yes:
                return
            worker.cancel()
            worker.wait(15000)
        super().reject()

    def accept(self) -> None:
        if self.done_page.launch.isVisible() and self.done_page.launch.isChecked():
            exe = Path(self.options()["dir"]) / f"{APP}.exe"
            if exe.exists():
                subprocess.Popen([str(exe)], cwd=str(exe.parent), creationflags=0x00000008)
        super().accept()


# ── Uninstallation ─────────────────────────────────────────────────────────────
def installed_dir() -> Path | None:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            return Path(winreg.QueryValueEx(key, "InstallLocation")[0])
    except OSError:
        return None


def uninstall(argv: list) -> int:
    target = None
    if "--dir" in argv:
        target = Path(argv[argv.index("--dir") + 1])
    else:
        exe = Path(sys.executable).resolve()
        here = exe.parent if (exe.parent / "src" / "qiroocr").exists() else None
        target = here or installed_dir()
        # An executable cannot delete itself; relaunch from a temporary copy.
        if target and getattr(sys, "frozen", False) and exe.parent == target:
            tmp = Path(tempfile.gettempdir()) / f"qiroocr-uninstall-{os.getpid()}.exe"
            shutil.copy2(exe, tmp)
            subprocess.Popen([str(tmp), "--uninstall", "--dir", str(target)] +
                             (["--lang", LANG["code"]]), creationflags=0x00000008)
            return 0
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    if target is None or not target.exists():
        QMessageBox.information(None, APP, T("un_done"))
        return 0
    box = QMessageBox()
    box.setWindowTitle(T("un_title"))
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(T("un_q", target))
    keep = QCheckBox(T("un_keep"))
    keep.setChecked(True)
    box.setCheckBox(keep)
    keep_models = QCheckBox(T("un_keep_models"))
    # QMessageBox only supports one checkbox directly; place the second in its layout.
    box.layout().addWidget(keep_models, box.layout().rowCount(), 0, 1, -1)
    go = box.addButton(T("un_btn"), QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    if box.clickedButton() is not go:
        return 1
    keep_names = set(USER_DATA) if keep.isChecked() else set()
    if keep_models.isChecked():
        keep_names |= {"models", ".tools"}
    left = []
    for item in target.iterdir():
        if item.name in keep_names:
            continue
        try:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
        except OSError:
            left.append(item.name)
    paths = shortcut_paths()
    for link in (paths["desktop"],):
        try:
            link.unlink(missing_ok=True)
        except OSError:
            pass
    shutil.rmtree(paths["menu_dir"], ignore_errors=True)
    if not keep_names and not left:
        try:
            target.rmdir()
        except OSError:
            pass
    try:
        import winreg
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
    except OSError:
        pass
    if left:
        QMessageBox.warning(None, APP, T("un_left", ", ".join(left[:12])))
    else:
        QMessageBox.information(None, APP, T("un_done"))
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if "--lang" in argv:
        code = argv[argv.index("--lang") + 1].strip().lower()
        LANG["code"] = "es" if code.startswith("es") else "en"
    else:
        LANG["code"] = "en"
    if "--uninstall" in argv:
        return uninstall(argv)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    wiz = SetupWizard()
    wiz.welcome.lang.setCurrentIndex(1 if LANG["code"] == "es" else 0)
    wiz.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
