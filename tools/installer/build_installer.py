"""Build instalador/QiroOCR-Setup.exe.

    venv-build\\Scripts\\python.exe tools\\installer\\build_installer.py [--no-presets]

Packages the application Python sources (payload.zip), bundled ONNX models (QiroJudge Vision
and QiroSign Vision), optional presets, LICENSE, third-party notices, and the setup wizard
(installer.py) into a single PyInstaller executable. Python environments and optional OneJev
models are not bundled: the wizard sets them up on the target machine only if requested.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = HERE / "build"
OUT = ROOT / "instalador"

FILES = [
    "QiroOCR.exe",
    "RUN.bat",
    "RUN-debug.bat",
    "RUN-onejev-lens.bat",
    "README.md",
    "LICENSE",
    "THIRD-PARTY-NOTICES.txt",
    "requirements.txt",
    "requirements-gpu.txt",
    "requirements-cpu.txt",
    "requirements-lens.txt",
    "requirements-onejev.txt",
    "setup_gpu.ps1",
    "setup_onejev.ps1",
    "setup_lens.bat",
]
OPTIONAL_FILES = [
    "README.es.md",
    "README_GPU.md",
    "README_GPU.es.md",
    "README_ONEJEV_LENS.md",
    "README_ONEJEV_LENS.es.md",
    "config.example.json",
]
# Plain Python sources are packaged directly alongside setup_onejev.py for optional installation.
SCRIPTS = ["scripts/setup_onejev.py"]
MODELS = [
    "models/qiro_judge_vision.onnx",
    "models/qiro_judge_vision.json",
    "models/qiro_sign_vision.onnx",
    "models/qiro_sign_vision.json",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo", ".log"}


def build_payload(dest: Path, src: Path) -> int:
    count = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in FILES:
            path = ROOT / name
            if not path.exists():
                raise SystemExit(f"Missing required file: {path}")
            z.write(path, name)
            count += 1
        for name in OPTIONAL_FILES:
            path = ROOT / name
            if path.is_file():
                z.write(path, name)
                count += 1
        for name in [*SCRIPTS, *MODELS]:
            path = ROOT / name
            if not path.exists():
                raise SystemExit(f"Missing required asset: {path}")
            z.write(path, name)
            count += 1
        for path in sorted(src.rglob("*")):
            rel = path.relative_to(src)
            if path.is_dir() or SKIP_PARTS & set(rel.parts) or path.suffix in SKIP_SUFFIX:
                continue
            z.write(path, "src/" + rel.as_posix())
            count += 1
    return count


def export_presets(dest: Path) -> int:
    cfg = ROOT / "config.json"
    data = {"presets": [], "active_preset_id": None}
    if cfg.exists():
        raw = json.loads(cfg.read_text(encoding="utf-8"))
        data = {"presets": raw.get("presets", []), "active_preset_id": raw.get("active_preset_id")}
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return len(data["presets"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-presets", action="store_true", help="Exclude presets from config.json")
    args = ap.parse_args()

    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    payload = WORK / "payload.zip"
    src = ROOT / "src"
    n = build_payload(payload, src)
    print(f"payload: {n} files, {payload.stat().st_size / 2**20:.1f} MB")
    presets = WORK / "presets.json"
    if args.no_presets:
        presets.write_text('{"presets": [], "active_preset_id": null}', encoding="utf-8")
    else:
        print(f"presets: {export_presets(presets)}")

    icon = ROOT / "src" / "qiroocr" / "assets" / "qiroocr.ico"
    png = ROOT / "src" / "qiroocr" / "assets" / "qiroocr.png"
    data = [payload, presets, icon, png, ROOT / "LICENSE", ROOT / "THIRD-PARTY-NOTICES.txt"]
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
           "--name", "QiroOCR-Setup", "--icon", str(icon),
           "--distpath", str(OUT), "--workpath", str(WORK / "pyi"), "--specpath", str(WORK),
           "--exclude-module", "PySide6.QtWebEngineCore", "--exclude-module", "PySide6.QtMultimedia",
           "--exclude-module", "PySide6.QtQml", "--exclude-module", "PySide6.QtQuick",
           "--exclude-module", "PySide6.QtPdf", "--exclude-module", "tkinter",
           # Bundle Mozilla CA roots for TLS downloads on clean Windows installs.
           "--hidden-import", "certifi", "--collect-data", "certifi"]
    for item in data:
        cmd += ["--add-data", f"{item}{';'}."]
    cmd.append(str(HERE / "installer.py"))
    subprocess.run(cmd, check=True)
    exe = OUT / "QiroOCR-Setup.exe"
    print(f"\nReady: {exe}  ({exe.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
