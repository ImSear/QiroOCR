"""Build QiroOCR installers and offline multi-volume packages per variant:

    QiroOCR-v4.1.0-Setup.exe                               (online: selects variant and downloads)
    QiroOCR-v4.1.0-windows-<variant>-Setup.exe             (preselects that variant)
    QiroOCR-v4.1.0-windows-<variant>.7z.001, .002...       (offline bundle, 1.9 GB parts)

Variants: nvidia-cuda-12.9, nvidia-cuda-12.6, nvidia-cuda-11.8, vulkan, cpu.

Each offline bundle includes portable Python 3.11, PaddleOCR and ONNX Runtime wheels for the
target variant (with QiroJudge Vision ONNX bundled as the primary visual validator), and Google Lens.
OneJev / llama.cpp are NOT bundled by default; pass ``--with-onejev`` only when packaging
the optional legacy validator.

    venv-build\\Scripts\\python.exe tools\\installer\\build_variants.py [--only cpu,vulkan] [--with-onejev] [--out instalador\\variants]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import installer as I  # noqa: E402  (shared variants, versions, and URLs)

VOLUME = 1_900_000_000
# PaddleOCR models used by the app (server models on GPU; mobile detector on CPU).
PADDLEX_MODELS = ("PP-OCRv5_server_det", "PP-OCRv5_server_rec", "PP-OCRv5_mobile_det",
                  "PP-LCNet_x1_0_textline_ori")


def paddlex_models() -> list[tuple[Path, str]]:
    roots = [ROOT / ".cache" / "paddlex" / "official_models", Path.home() / ".paddlex" / "official_models"]
    found = []
    for name in PADDLEX_MODELS:
        src = next((r / name for r in roots if (r / name / "inference.yml").exists()), None)
        if src is None:
            raise SystemExit(f"Missing PaddleOCR model {name} (open the app once to cache it)")
        found.append((src, f"paddlex/{name}"))
    return found
PYTHON_EXE = ROOT / "venv-build" / "Scripts" / "python.exe"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pip_wheel(dest: Path, args: list, marker: str, extra_links: tuple[Path, ...] = ()) -> Path:
    done = dest / ".ok"
    if done.exists() and done.read_text() == marker:
        log(f"  wheels already prepared: {dest.name}")
        return dest
    tmp = dest.with_name(dest.name + ".new")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    local_links: list[str] = []
    for cand in (dest, *extra_links):
        if cand and Path(cand).is_dir():
            local_links += ["--find-links", str(cand)]
    cmd = [str(PYTHON_EXE), "-m", "pip", "wheel", "--progress-bar", "off", "--wheel-dir", str(tmp),
           *local_links, "pip", *args]
    log("  " + " ".join(cmd[3:]))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    (tmp / ".ok").write_text(marker)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.replace(dest)
    return dest


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log(f"  downloading {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "QiroOCR-build"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dest)
    return dest


def llama_archives(cache: Path, flavor: str) -> list[Path]:
    names = [f"llama-{I.LLAMA_TAG}-bin-win-{flavor}-x64.zip"]
    if flavor.startswith("cuda"):
        names.append(f"cudart-llama-bin-win-{flavor}-x64.zip")
    cache.mkdir(parents=True, exist_ok=True)
    return [fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{I.LLAMA_TAG}/{n}", cache / n)
            for n in names]


def python_dir() -> Path:
    runtime = ROOT / ".runtime"
    dirs = sorted(d for d in runtime.glob("cpython-3.11.*-windows-x86_64-none") if (d / "python.exe").exists())
    if not dirs:
        raise SystemExit("Python 3.11 not found in .runtime (run setup_gpu.ps1)")
    return dirs[-1].resolve()


def write_archive(target: Path, entries: list[tuple[Path, str]], manifest: dict) -> list[Path]:
    import multivolumefile
    import py7zr

    for old in target.parent.glob(target.name + ".*"):
        old.unlink()
    files = []
    for src, arc in entries:
        if src.is_dir():
            files += [(f, f"{arc}/{f.relative_to(src).as_posix()}") for f in sorted(src.rglob("*"))
                      if f.is_file() and "__pycache__" not in f.parts and f.name != ".ok"]
        else:
            files.append((src, arc))
    total = sum(f.stat().st_size for f, _ in files)
    log(f"  {len(files)} files, {total / 2**30:.2f} GB -> {target.name}.001...")
    manifest_path = target.parent / f".{target.name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with multivolumefile.MultiVolume(str(target), mode="wb", volume=VOLUME, ext_digits=3) as vol:
        with py7zr.SevenZipFile(vol, "w", filters=[{"id": py7zr.FILTER_COPY}]) as z:
            z.write(manifest_path, "package/manifest.json")
            for n, (f, arc) in enumerate(files):
                z.write(f, f"package/{arc}")
                if n % 500 == 0:
                    log(f"    {n}/{len(files)}")
    manifest_path.unlink()
    return sorted(target.parent.glob(target.name + ".*"))


def build_setup(out: Path, variants: list[str]) -> None:
    log("Building installer executable")
    subprocess.run([str(PYTHON_EXE), str(HERE / "build_installer.py"), "--no-presets"], check=True, cwd=str(ROOT))
    built = ROOT / "instalador" / "QiroOCR-Setup.exe"
    shutil.copy2(built, out / f"QiroOCR-v{I.VERSION}-Setup.exe")
    for v in variants:
        shutil.copy2(built, out / f"QiroOCR-v{I.VERSION}-windows-{v}-Setup.exe")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="Comma-separated variants (default: all)")
    ap.add_argument("--out", default="instalador/variants")
    ap.add_argument("--cache", default="instalador/cache")
    ap.add_argument("--no-setup", action="store_true", help="Do not rebuild the setup .exe")
    ap.add_argument("--with-onejev", action="store_true",
                    help="Also bundle optional legacy OneJev-0.8B validator and llama.cpp")
    args = ap.parse_args()
    variants = [v.strip() for v in args.only.split(",")] if args.only else list(I.VARIANTS)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out = out / f"v{I.VERSION}"
    cache = Path(args.cache)
    if not cache.is_absolute():
        cache = ROOT / cache
    out.mkdir(parents=True, exist_ok=True)

    for rel in ("models/qiro_judge_vision.onnx", "models/qiro_judge_vision.json"):
        if not (ROOT / rel).exists():
            raise SystemExit(f"Missing {rel} (primary QiroJudge Vision validator)")

    py = python_dir()
    log(f"Portable Python: {py}")
    model = ROOT / "models" / "onejev-0.8b"
    onejev = None
    if args.with_onejev:
        if not (model / "OneJev-0.8B.Q8_0.gguf").exists():
            raise SystemExit("Missing models/onejev-0.8b (run scripts/setup_onejev.py --models 0.8b)")
        log("Shared wheels: Lens and OneJev (optional)")
        onejev = pip_wheel(cache / "wheels" / "onejev", [f"qev @ {I.QEV_URL}"], I.QEV_URL)
    else:
        log("Shared wheels: Lens (QiroJudge Vision ONNX is bundled in setup)")
    lens = pip_wheel(cache / "wheels" / "lens", ["-r", str(ROOT / "requirements-lens.txt")], "lens-1")

    if not args.no_setup:
        build_setup(out, variants)

    for variant in variants:
        spec = I.VARIANTS[variant]
        log(f"=== {variant}")
        req = I.paddle_requirement(variant)
        index = []
        if spec["cu"]:
            index = ["--index-url", I.PADDLE_INDEX.format(spec["cu"]), "--extra-index-url", "https://pypi.org/simple"]
        key = spec["cu"] or "cpu"
        extra = I.extra_requirements(variant)
        main_wheels = pip_wheel(cache / "wheels" / f"main-{key}",
                                [*index, req, *extra, "-r", str(ROOT / "requirements.txt")],
                                f"{req}|{key}|{'+'.join(extra)}|4",
                                extra_links=(cache / "wheels" / "main-cpu",))
        entries = [(py, "python"), (main_wheels, "wheels/main"), (lens, "wheels/lens")]
        if args.with_onejev:
            zips = llama_archives(cache / "llama", spec["llama"])
            entries.append((onejev, "wheels/onejev"))
            for item in sorted(model.iterdir()):
                if item.name.endswith("Q4_K_M.gguf") and spec["cu"]:
                    continue                      # Q4_K_M is intended for CPU / integrated graphics
                entries.append((item, f"models/onejev-0.8b/{item.name}"))
            entries += [(z, f"llama/{z.name}") for z in zips]
        entries += paddlex_models()
        uv = ROOT / ".tools" / "uv" / "uv.exe"
        if uv.exists():
            entries.append((uv, "uv/uv.exe"))     # installs wheels in parallel (faster than pip)
        onnx_dir = ROOT / "models" / "onnx-ocr"
        if onnx_dir.is_dir():
            entries += [(f, f"onnx-ocr/{f.name}") for f in sorted(onnx_dir.glob("*.onnx"))]
        manifest = {"app": "QiroOCR", "version": I.VERSION, "variant": variant, "paddle": req,
                    "validator": "qirojudge-onnx",
                    "llama": f"{I.LLAMA_TAG}-{spec['llama']}" if args.with_onejev else "none",
                    "python": py.name,
                    "built": time.strftime("%Y-%m-%d %H:%M:%S")}
        parts = write_archive(out / f"QiroOCR-v{I.VERSION}-windows-{variant}.7z", entries, manifest)
        for part in parts:
            log(f"  {part.name}  {part.stat().st_size / 2**30:.2f} GB")

    log(f"Done: {out}")


if __name__ == "__main__":
    main()
