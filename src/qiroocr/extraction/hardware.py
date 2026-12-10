"""Hardware detection and adaptive performance profiles.

Automatically adapts parallelism, batch sizes, CPU threads, and workers to any
machine: PC with NVIDIA/AMD/Intel GPU, laptop with integrated GPU, or CPU-only host.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys

_HW_CACHE: dict | None = None

VALID_PROFILES = ("auto", "max", "balanced", "laptop")


def _physical_cores() -> int:
    """Approximate physical CPU core count (supports multi-socket Xeon and systems without wmic)."""
    logical = os.cpu_count() or 2
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "NumberOfCores"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
            if vals:
                return max(1, sum(vals))
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty NumberOfCores) -join \"`n\""],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
            if vals:
                return max(1, sum(vals))
        except Exception:
            pass
    else:
        try:
            phys_id = core_id = None
            pairs: set[tuple[str, str]] = set()
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
                    elif not line.strip():
                        if phys_id is not None and core_id is not None:
                            pairs.add((phys_id, core_id))
                        phys_id = core_id = None
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return max(1, len(pairs))
        except Exception:
            pass
    return max(1, logical // 2 if logical >= 4 else logical)


def _total_ram_mb() -> int:
    """Total physical RAM in MiB."""
    if sys.platform == "win32":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatus()
            ms.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb // 1024
    except Exception:
        pass
    return 8192


def _display_adapters() -> list[str]:
    """List system graphics adapters (Windows/generic)."""
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join \"`n\""],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            names = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if names:
                return names
        except Exception:
            pass
    return []


def _cuda_gpu_info() -> tuple[str, int]:
    """Return ``(cuda_gpu_name, vram_mb)`` via nvidia-smi, or ``('', 0)`` if unavailable."""
    from qiroocr.validation.runtime import detect_gpu_vram_mb

    vram = int(detect_gpu_vram_mb() or 0)
    if vram <= 0:
        return "", 0
    name = "NVIDIA CUDA GPU"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            name = lines[0]
    except Exception:
        pass
    return name, vram


def _ort_providers() -> list[str]:
    try:
        from qiroocr.extraction.onnx_ocr import _ensure_cuda_dlls
        _ensure_cuda_dlls()
    except Exception:
        pass
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:
        return []


def detect_hardware(refresh: bool = False) -> dict:
    """Inspect CPU, RAM, GPUs, and available ONNX providers (cached)."""
    global _HW_CACHE
    if _HW_CACHE is not None and not refresh:
        return dict(_HW_CACHE)
    logical = max(1, os.cpu_count() or 2)
    physical = _physical_cores()
    ram_mb = _total_ram_mb()
    cuda_name, cuda_vram_mb = _cuda_gpu_info()
    adapters = _display_adapters()
    ort_providers = _ort_providers()
    has_dml = "DmlExecutionProvider" in ort_providers
    has_cuda_ort = "CUDAExecutionProvider" in ort_providers
    has_openvino = "OpenVINOExecutionProvider" in ort_providers
    is_discrete_amd_intel = any(
        any(
            tok in a.lower()
            for tok in (
                "radeon rx", "radeon instinct", "radeon pro", "firepro",
                "arc ", "arc(", "intel(r) arc",
                "nvidia", "geforce", "rtx", "gtx", "quadro",
            )
        )
        for a in adapters
    )
    info = {
        "cpu_name": platform.processor() or "CPU",
        "physical_cores": physical,
        "logical_cores": logical,
        "ram_mb": ram_mb,
        "cuda_name": cuda_name,
        "cuda_vram_mb": cuda_vram_mb,
        "adapters": adapters,
        "ort_providers": ort_providers,
        "has_dml": has_dml,
        "has_cuda_ort": has_cuda_ort,
        "has_openvino": has_openvino,
        "has_discrete_gpu": bool(cuda_vram_mb > 0 or is_discrete_amd_intel),
    }
    _HW_CACHE = info
    return dict(info)


def resolve_perf_profile(cfg_globals: dict | None = None, hw: dict | None = None) -> dict:
    """Compute optimal runtime parameters for the detected hardware and chosen profile.

    Profiles:
    - ``auto``: highest stable throughput for the detected GPU/CPU/RAM.
    - ``max``: maximum saturation (large batches and more parallel workers).
    - ``balanced``: balanced speed/resource usage for mid-range PCs or laptops.
    - ``laptop``: lower noise/thermals, lower RAM/VRAM usage, reserves CPU threads.
    """
    g = cfg_globals or {}
    hw = hw or detect_hardware()
    profile = str(g.get("perf_profile", "auto") or "auto").strip().lower()
    if profile not in VALID_PROFILES:
        profile = "auto"

    phys = max(1, int(hw.get("physical_cores", 4)))
    logical = max(1, int(hw.get("logical_cores", 4)))
    ram_mb = max(1024, int(hw.get("ram_mb", 8192)))
    vram_mb = int(hw.get("cuda_vram_mb", 0) or 0)
    has_dml = bool(hw.get("has_dml"))
    has_discrete = bool(hw.get("has_discrete_gpu"))

    device_pref = str(g.get("device", "auto") or "auto").strip().lower()
    force_cpu = device_pref == "cpu"

    # Effective compute tier
    if not force_cpu and (vram_mb >= 8000 or (has_dml and has_discrete and vram_mb == 0)):
        # Capable dedicated GPU (NVIDIA RTX/GTX, AMD RX, Intel Arc)
        if profile == "laptop":
            chunks = 1
            batch_size = 8
            det_bs = 8
            rec_bs = 16
            lens_workers = 2
            onejev_parallel = 2
            intra = max(1, phys - 1)
        elif profile == "balanced":
            chunks = 2
            batch_size = 16
            det_bs = 8 if vram_mb == 0 else 16
            rec_bs = 16
            lens_workers = 4
            onejev_parallel = 2 if vram_mb < 8000 else 4
            intra = max(1, phys // 2)
        elif profile == "max":
            chunks = 4 if vram_mb >= 24000 else (3 if vram_mb == 0 and ram_mb < 24000 else (4 if vram_mb == 0 else 3))
            batch_size = 16 if vram_mb == 0 else 32
            det_bs = 16 if vram_mb == 0 else 32
            rec_bs = 16 if vram_mb == 0 else 32
            lens_workers = 8
            onejev_parallel = 8 if vram_mb >= 40000 else (6 if vram_mb >= 20000 else 4)
            intra = max(1, min(8, phys))
        else:  # auto
            chunks = 4 if vram_mb >= 40000 else (2 if vram_mb == 0 and ram_mb < 24000 else (3 if vram_mb >= 11500 or vram_mb == 0 else 2))
            batch_size = 32 if vram_mb >= 11500 else 16
            det_bs = 32 if vram_mb >= 11500 else (8 if vram_mb == 0 else 16)
            rec_bs = 32 if vram_mb >= 11500 else 16
            lens_workers = 6
            onejev_parallel = "auto"
            intra = max(1, min(8, phys))
    elif not force_cpu and (vram_mb >= 3500 or has_dml):
        # Entry-level GPU / laptop dGPU / DirectML iGPU
        if profile == "laptop":
            chunks, batch_size, det_bs, rec_bs, lens_workers, onejev_parallel = 1, 8, 8, 16, 2, 1
        elif profile == "max":
            chunks, batch_size, det_bs, rec_bs, lens_workers, onejev_parallel = 2, 16, 16, 16, 6, 2
        else:
            chunks, batch_size, det_bs, rec_bs, lens_workers, onejev_parallel = 2, 16, 16, 16, 4, 2
        intra = max(1, phys // max(1, chunks))
    else:
        # CPU-only (VPS / multi-core Xeon, PC without dedicated GPU, or laptop)
        max_by_cores = max(1, phys // 4)
        max_by_ram = max(1, (ram_mb - 2048) // 2500)
        if profile == "laptop":
            chunks = 1
            batch_size = 8
            det_bs = 1
            rec_bs = 8
            lens_workers = 2
            onejev_parallel = 1
            intra = max(1, min(8, phys - 1))
        elif profile == "balanced":
            base_chunks = 2 if (logical >= 8 and ram_mb >= 10000) else 1
            chunks = max(base_chunks, min(4, max_by_cores, max_by_ram))
            batch_size = 16 if phys >= 12 else 8
            det_bs = 1
            rec_bs = 16 if phys >= 16 else 8
            lens_workers = min(12, max(4, chunks * 2))
            onejev_parallel = 2 if (phys >= 16 and ram_mb >= 16000) else 1
            intra = max(1, min(8, phys // chunks))
        elif profile == "max":
            base_chunks = 3 if (logical >= 16 and ram_mb >= 20000) else (2 if logical >= 8 and ram_mb >= 10000 else 1)
            chunks = max(base_chunks, min(12, max_by_cores, max_by_ram))
            batch_size = 16
            det_bs = 2
            rec_bs = 16
            lens_workers = min(12, max(6, chunks * 2))
            onejev_parallel = 2 if ram_mb >= 16000 else 1
            intra = max(1, min(8, phys // chunks))
        else:  # auto CPU
            base_chunks = 3 if (logical >= 16 and ram_mb >= 20000) else (2 if logical >= 8 and ram_mb >= 10000 else 1)
            chunks = max(base_chunks, min(8, max_by_cores, max_by_ram))
            batch_size = 16 if phys >= 12 else (12 if chunks > 1 else 8)
            det_bs = 2 if phys >= 16 else 1
            rec_bs = 16 if phys >= 16 else 8
            lens_workers = min(12, max(4, chunks * 2))
            onejev_parallel = 2 if (phys >= 16 and ram_mb >= 16000) else 1
            intra = max(1, min(8, phys // chunks))

    return {
        "profile": profile,
        "ocr_chunks": chunks,
        "batch_size": batch_size,
        "det_batch_size": det_bs,
        "rec_batch_size": rec_bs,
        "cpu_intra_threads": max(1, int(intra)),
        "lens_workers": lens_workers,
        "onejev_parallel": onejev_parallel,
        "prefetch_capacity": 4 if profile == "laptop" else 8,
    }


def hardware_summary(cfg_globals: dict | None = None) -> dict:
    """Human-readable summary of detected hardware and recommended configuration."""
    hw = detect_hardware()
    rec = resolve_perf_profile(cfg_globals, hw)
    gpus = hw["adapters"] or ([hw["cuda_name"]] if hw["cuda_name"] else [])
    gpu_str = ", ".join(gpus) if gpus else "CPU only (no dedicated GPU)"
    if hw["cuda_vram_mb"]:
        gpu_str += f" ({hw['cuda_vram_mb']} MiB VRAM)"
    return {
        **hw,
        "recommended": rec,
        "summary_text": (
            f"CPU: {hw['physical_cores']} cores / {hw['logical_cores']} threads · "
            f"RAM: {hw['ram_mb'] // 1024} GiB · GPU: {gpu_str} · "
            f"Profile {rec['profile']}: {rec['ocr_chunks']} stream(s), batch {rec['batch_size']}"
        ),
    }
