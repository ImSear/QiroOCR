"""PP-OCRv5 with ONNX Runtime: the same mobile detector and server recognizer as PaddleOCR,
with true batched inference, cached device selection, and support for DirectML GPUs
(AMD/Intel/NVIDIA), CUDA, and multi-threaded CPU.

Reproduces PaddleOCR's preprocessing and postprocessing (detector DBPostProcess, recognizer
CTC decoding) so boxes and texts match. The classes mirror ``paddleocr.TextDetection`` /
``TextRecognition`` (``predict`` -> ``dt_polys`` / ``rec_text``) so ``FastCpuOcr`` uses
them unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys
import threading
import time
from typing import Any
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models" / "onnx-ocr"
DEVICE_CACHE = ROOT / ".cache" / "onnx-device.json"

# Models converted from PP-OCRv5 by RapidAI (Apache-2.0).
_MODELSCOPE_PPOCRV5 = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv5"
MODELS = {
    "det": ("ch_PP-OCRv5_det_mobile.onnx",
            (f"{_MODELSCOPE_PPOCRV5}/det/ch_PP-OCRv5_det_mobile.onnx",),
            "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"),
    "det_server": ("ch_PP-OCRv5_det_server.onnx",
                   (f"{_MODELSCOPE_PPOCRV5}/det/ch_PP-OCRv5_det_server.onnx",),
                   "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad"),
    "rec": ("ch_PP-OCRv5_rec_server.onnx",
            (f"{_MODELSCOPE_PPOCRV5}/rec/ch_PP-OCRv5_rec_server.onnx",),
            "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a"),
    "rec_ch_mobile": ("ch_PP-OCRv5_rec_mobile.onnx",
                      (f"{_MODELSCOPE_PPOCRV5}/rec/ch_PP-OCRv5_rec_mobile.onnx",),
                      "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"),
    "rec_latin": ("latin_PP-OCRv5_rec_mobile.onnx",
                  (f"{_MODELSCOPE_PPOCRV5}/rec/latin_PP-OCRv5_rec_mobile.onnx",),
                  "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a"),
    "rec_en": ("en_PP-OCRv5_rec_mobile.onnx",
               (f"{_MODELSCOPE_PPOCRV5}/rec/en_PP-OCRv5_rec_mobile.onnx",),
               "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8"),
    "rec_eslav": ("eslav_PP-OCRv5_rec_mobile.onnx",
                  (f"{_MODELSCOPE_PPOCRV5}/rec/eslav_PP-OCRv5_rec_mobile.onnx",),
                  "08705d6721849b1347d26187f15a5e362c431963a2a62bfff4feac578c489aab"),
    "rec_korean": ("korean_PP-OCRv5_rec_mobile.onnx",
                   (f"{_MODELSCOPE_PPOCRV5}/rec/korean_PP-OCRv5_rec_mobile.onnx",),
                   "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"),
    "rec_cyrillic": ("cyrillic_PP-OCRv5_rec_mobile.onnx",
                     (f"{_MODELSCOPE_PPOCRV5}/rec/cyrillic_PP-OCRv5_rec_mobile.onnx",),
                     "90f761b4bfcce0c8c561c0cb5c887b0971d3ec01c32164bdf7374a35b0982711"),
    "rec_arabic": ("arabic_PP-OCRv5_rec_mobile.onnx",
                   (f"{_MODELSCOPE_PPOCRV5}/rec/arabic_PP-OCRv5_rec_mobile.onnx",),
                   "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295"),
    "rec_el": ("el_PP-OCRv5_rec_mobile.onnx",
               (f"{_MODELSCOPE_PPOCRV5}/rec/el_PP-OCRv5_rec_mobile.onnx",),
               "b4368bccd557123c702b7549fee6cd1e94b581337d1c9b65310f109131542b7f"),
    "rec_th": ("th_PP-OCRv5_rec_mobile.onnx",
               (f"{_MODELSCOPE_PPOCRV5}/rec/th_PP-OCRv5_rec_mobile.onnx",),
               "de541dd83161c241ff426f7ecfd602a0ba77d686cf3ab9a6c255ea82fd08006e"),
    "rec_devanagari": ("devanagari_PP-OCRv5_rec_mobile.onnx",
                       (f"{_MODELSCOPE_PPOCRV5}/rec/devanagari_PP-OCRv5_rec_mobile.onnx",),
                       "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e"),
    "rec_ta": ("ta_PP-OCRv5_rec_mobile.onnx",
               (f"{_MODELSCOPE_PPOCRV5}/rec/ta_PP-OCRv5_rec_mobile.onnx",),
               "a42448808b7dea87597336f12438935f40353f1949e8360acd9e06b4da21bfe1"),
    "rec_te": ("te_PP-OCRv5_rec_mobile.onnx",
               (f"{_MODELSCOPE_PPOCRV5}/rec/te_PP-OCRv5_rec_mobile.onnx",),
               "a3690451b50028a09a3316a1274f7c05728151ea3f8fd392696397a7fefcbd92"),
}

_LANG_ALIASES = {
    "zh": "ch", "zh-cn": "ch", "zh_cn": "ch", "chinese": "ch",
    "zh-tw": "chinese_cht", "zh_tw": "chinese_cht", "zh-hant": "chinese_cht",
    "ja": "japan", "jp": "japan",
    "ko": "korean",
    "english": "en",
    "spa": "es", "spanish": "es", "es_es": "es", "es-es": "es", "es-419": "es", "es_419": "es",
    "de": "german", "french": "fr",
}

CH_LANGS = frozenset({"ch", "chinese_cht", "japan"})
EN_LANGS = frozenset({"en"})
LATIN_LANGS = frozenset({
    "es", "fr", "german", "it", "pt", "nl", "pl", "ro", "tr", "vi", "id", "ms",
    "cs", "hu", "sv", "no", "da", "fi", "ca", "eu", "gl", "la", "latin",
    "af", "az", "bs", "cy", "et", "ga", "hr", "is", "ku", "lt", "lv", "mi",
    "mt", "oc", "pi", "rs_latin", "sk", "sl", "sq", "sw", "tl", "uz",
})
ESLAV_LANGS = frozenset({"ru", "be", "uk", "eslav"})
KOREAN_LANGS = frozenset({"korean"})
CYRILLIC_LANGS = frozenset({"rs_cyrillic", "bg", "mn", "kk", "ky", "tg", "mk", "tt", "cv", "ba", "cyrillic"})
ARABIC_LANGS = frozenset({"ar", "fa", "ug", "ur", "ps", "sd", "arabic"})
DEVANAGARI_LANGS = frozenset({"hi", "mr", "ne", "sa", "devanagari"})
OTHER_SCRIPT_LANGS = frozenset({"el", "th", "ta", "te"})

SUPPORTED_LANGS = (
    CH_LANGS | EN_LANGS | LATIN_LANGS | ESLAV_LANGS | KOREAN_LANGS
    | CYRILLIC_LANGS | ARABIC_LANGS | DEVANAGARI_LANGS | OTHER_SCRIPT_LANGS
)


def normalize_lang(lang: str | None) -> str:
    """Normalize application or user language codes to canonical OCR codes."""
    code = (lang or "ch").strip().lower()
    return _LANG_ALIASES.get(code, code or "ch")


def supports_lang(lang: str | None) -> bool:
    """Return whether the language has a direct ONNX recognition model."""
    return normalize_lang(lang) in SUPPORTED_LANGS


def rec_model_kind(lang: str | None = None, models_pref: str = "auto") -> str:
    """Return the ``MODELS`` key for the appropriate ONNX recognizer for ``lang``."""
    norm = normalize_lang(lang)
    pref = (models_pref or "auto").strip().lower()
    if norm in CH_LANGS:
        return "rec_ch_mobile" if pref == "mobile" else "rec"
    if norm in EN_LANGS:
        return "rec_en"
    if norm in LATIN_LANGS:
        return "rec_latin"
    if norm in ESLAV_LANGS:
        return "rec_eslav"
    if norm in KOREAN_LANGS:
        return "rec_korean"
    if norm in CYRILLIC_LANGS:
        return "rec_cyrillic"
    if norm in ARABIC_LANGS:
        return "rec_arabic"
    if norm in DEVANAGARI_LANGS:
        return "rec_devanagari"
    if norm in OTHER_SCRIPT_LANGS:
        return f"rec_{norm}"
    return "rec"


_CUDA_DLL_LOCK = threading.Lock()
_CUDA_DLL_DONE = False
_CUDA_DLL_HANDLES: list = []


def _ensure_cuda_dlls() -> None:
    """Register pip ``nvidia/*/bin`` directories (CUDA/cuDNN) on Windows before loading ORT-CUDA.

    Without this, ``onnxruntime-gpu`` cannot find ``cudnn64_9.dll``/``cublas64_12.dll`` and
    silently falls back to CPU. Harmless on hosts without NVIDIA or with DirectML/CPU.
    """
    global _CUDA_DLL_DONE
    if _CUDA_DLL_DONE:
        return
    with _CUDA_DLL_LOCK:
        if _CUDA_DLL_DONE:
            return
        _CUDA_DLL_DONE = True
        if os.name != "nt":
            return
        roots = []
        for base in dict.fromkeys([sys.prefix, getattr(sys, "base_prefix", sys.prefix)]):
            roots.append(Path(base) / "Lib" / "site-packages" / "nvidia")
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        for nv in roots:
            if not nv.is_dir():
                continue
            for sub in sorted(nv.glob("*/bin")):
                if not sub.is_dir():
                    continue
                s = str(sub)
                try:
                    if hasattr(os, "add_dll_directory"):
                        _CUDA_DLL_HANDLES.append(os.add_dll_directory(s))
                except OSError:
                    pass
                if s not in path_parts:
                    path_parts.insert(0, s)
        os.environ["PATH"] = os.pathsep.join(p for p in path_parts if p)


def available() -> bool:
    _ensure_cuda_dlls()
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _dml_batch_bucket(n: int) -> int:
    """Bucket batch sizes into fixed sizes for DirectML (DX12) and CUDA (cuDNN Frontend)."""
    if n <= 1:
        return 1
    for bucket in (4, 8, 16, 32):
        if n <= bucket:
            return bucket
    return ((n + 15) // 16) * 16


def _dml_rec_width(raw_w: int) -> int:
    """Quantize CTC recognition width to multiples of 160 px under DirectML."""
    w = max(320, int(raw_w))
    return ((w + 159) // 160) * 160


def _dml_det_canvas(rh: int, rw: int) -> tuple[int, int]:
    """Quantize detection canvas dimensions to multiples of 64 px under DirectML."""
    return (max(64, ((int(rh) + 63) // 64) * 64), max(64, ((int(rw) + 63) // 64) * 64))


def _dml_rec_batch_cap(width: int, bs: int) -> int:
    """Cap CTC batch size by width under DirectML to avoid exhausting shared VRAM/RAM."""
    if width >= 2080:
        return min(bs, 4)
    if width >= 1120:
        return min(bs, 8)
    return min(bs, 16)


def _format_ort_error(exc: BaseException) -> str:
    """Decode Windows CP1252 native messages when pybind11 fails with UnicodeDecodeError."""
    if isinstance(exc, UnicodeDecodeError) and isinstance(exc.object, (bytes, bytearray)):
        decoded = bytes(exc.object).decode("cp1252", errors="replace").strip()
        return f"UnicodeDecodeError (cp1252): {decoded}"
    return f"{type(exc).__name__}: {exc}"


def model_path(kind: str) -> Path:
    name, urls, sha = MODELS[kind]
    if isinstance(urls, str):
        urls = (urls,)
    path = MODEL_DIR / name
    if path.exists():
        return path
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    last_err: Exception | None = None
    for url in urls:
        for attempt in range(2):
            if path.exists():
                return path
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "QiroOCR"}), timeout=120) as r, \
                        open(tmp, "wb") as out:
                    digest = hashlib.sha256()
                    while chunk := r.read(1 << 20):
                        digest.update(chunk)
                        out.write(chunk)
                if digest.hexdigest() != sha:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"The downloaded {name} model does not match its fingerprint")
                tmp.replace(path)
                return path
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
                if attempt == 0:
                    time.sleep(0.5)
    raise RuntimeError(f"Could not download model {name}: {last_err}") from last_err


_DML_SESSION_LOCK = threading.Lock()
_DML_SESSIONS: dict[tuple[str, int], tuple[Any, threading.Lock]] = {}


def fp16_model_path(kind: str) -> Path:
    """Return the ``*_fp16.onnx`` variant if it exists next to the FP32 model."""
    base = model_path(kind)
    cand = base.with_name(f"{base.stem}_fp16{base.suffix}")
    return cand if cand.is_file() else base


def _use_fp16_rec(provider: str, model_kind: str) -> bool:
    if provider != "CUDAExecutionProvider":
        return False
    mode = os.environ.get("QIRO_OCR_FP16", "0").strip().lower()
    if mode not in ("1", "on", "true", "yes"):
        return False
    return model_kind in ("rec", "rec_latin")


def _session_with_lock(path: Path, provider: str, device_id: int = 0,
                       intra_threads: int | None = None) -> tuple[Any, threading.Lock]:
    """Create or reuse an ONNX Runtime session paired with an execution lock.

    In ``onnxruntime-directml``, destroying one DirectML session while another is alive
    corrupts the shared allocator and causes an access violation (0xc0000005), so
    ``DmlExecutionProvider`` sessions are kept alive for the process lifetime.
    """
    _ensure_cuda_dlls()
    import onnxruntime as ort
    resolved = Path(path).resolve()
    did = int(device_id)
    if provider == "DmlExecutionProvider":
        key = (str(resolved), did)
        with _DML_SESSION_LOCK:
            cached = _DML_SESSIONS.get(key)
            if cached is not None:
                return cached
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_mem_pattern = False            # required by DirectML
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [("DmlExecutionProvider", {"device_id": did}), "CPUExecutionProvider"]
            sess = ort.InferenceSession(str(resolved), sess_options=opts, providers=providers)
            entry = (sess, threading.Lock())
            _DML_SESSIONS[key] = entry
            return entry

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "CUDAExecutionProvider":
        # HEURISTIC avoids exhaustive cuDNN search per new shape (varying line widths).
        algo = os.environ.get("QIRO_OCR_CUDNN_ALGO", "HEURISTIC").strip().upper() or "HEURISTIC"
        providers = [("CUDAExecutionProvider", {"device_id": did, "cudnn_conv_algo_search": algo}),
                     "CPUExecutionProvider"]
    else:
        if intra_threads is None:
            from qiroocr.extraction.hardware import detect_hardware
            intra_threads = max(1, min(8, int(detect_hardware().get("physical_cores", 4))))
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(resolved), sess_options=opts, providers=providers), threading.Lock()


def _session(path: Path, provider: str, device_id: int = 0, intra_threads: int | None = None):
    return _session_with_lock(path, provider, device_id=device_id, intra_threads=intra_threads)[0]


def _ensure_cpu_session(holder, kind: str):
    """Initialize the safe CPU fallback session for DirectML once."""
    sess = getattr(holder, "_cpu_session", None)
    if sess is not None:
        return sess, holder._cpu_lock, holder._cpu_input
    init_lock = getattr(holder, "_cpu_init_lock", None)
    if init_lock is None:
        init_lock = holder._cpu_init_lock = threading.Lock()
    with init_lock:
        if getattr(holder, "_cpu_session", None) is None:
            sess, run_lock = _session_with_lock(
                model_path(kind),
                "CPUExecutionProvider",
                device_id=0,
                intra_threads=getattr(holder, "_intra_threads", None),
            )
            holder._cpu_session = sess
            holder._cpu_lock = run_lock
            holder._cpu_input = sess.get_inputs()[0].name
        return holder._cpu_session, holder._cpu_lock, holder._cpu_input


class OnnxDetection:
    """Detector DB postprocessing using PaddleOCR PP-OCRv5_mobile_det settings (960 px long side)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    INV_SCALE = (1.0 / (255.0 * STD)).astype(np.float32)
    SHIFT = (-MEAN / STD).astype(np.float32)

    def __init__(self, provider="CPUExecutionProvider", limit_side=960, thresh=0.3, box_thresh=0.6,
                 unclip=1.5, device_id: int = 0, intra_threads: int | None = None,
                 batch_size: int | None = None):
        self.provider = provider
        self.device_id = int(device_id)
        self._intra_threads = intra_threads
        self._cpu_session = None
        self._cpu_lock = None
        self._cpu_input = None
        self._cpu_init_lock = threading.Lock()
        self.session, self._run_lock = _session_with_lock(
            model_path("det"), provider, device_id=self.device_id, intra_threads=intra_threads
        )
        self.input = self.session.get_inputs()[0].name
        self.limit_side, self.thresh, self.box_thresh, self.unclip = limit_side, thresh, box_thresh, unclip
        default_bs = 8 if provider == "DmlExecutionProvider" else (16 if provider != "CPUExecutionProvider" else 1)
        self.batch_size = int(batch_size) if batch_size else default_bs

    def _eff_limit_side(self, h: int, w: int, limit_side: int | None) -> int:
        lim = int(limit_side or self.limit_side)
        if limit_side is None and h <= 96 and w >= 12 * max(1, h):
            # Avoid squashing short panoramic strips (e.g., 1888x59) below ~64 px height.
            return max(lim, min(w, 1920))
        return lim

    def _prep(self, image, limit_side: int | None = None):
        h, w = image.shape[:2]
        lim = self._eff_limit_side(h, w, limit_side)
        ratio = min(1.0, lim / max(h, w))
        rh = max(int(round(h * ratio / 32) * 32), 32)
        rw = max(int(round(w * ratio / 32) * 32), 32)
        interp = cv2.INTER_AREA if (rw < w or rh < h) else cv2.INTER_LINEAR
        resized = cv2.resize(image, (rw, rh), interpolation=interp) if (rw != w or rh != h) else image
        x = resized.astype(np.float32)
        x *= self.INV_SCALE
        x += self.SHIFT
        x = x.transpose(2, 0, 1)
        pad_h, pad_w = _dml_det_canvas(rh, rw) if self.provider == "DmlExecutionProvider" else (max(64, rh), max(64, rw))
        if (pad_h, pad_w) != (rh, rw):
            padded = np.zeros((3, pad_h, pad_w), dtype=np.float32)
            padded[:, :rh, :rw] = x
            x = padded
        return x, (h / rh, w / rw), (rh, rw), (pad_h, pad_w)

    def _run_cpu(self, batch_x):
        sess, lock, inp = _ensure_cpu_session(self, "det")
        with lock:
            return sess.run(None, {inp: batch_x})[0]

    def _run_tensor(self, batch_x, n: int):
        try:
            with self._run_lock:
                return self.session.run(None, {self.input: batch_x})[0][:n]
        except Exception as exc:
            if self.provider != "DmlExecutionProvider":
                raise
            print(f"DirectML det failed ({_format_ort_error(exc)}); safe retry", file=sys.stderr, flush=True)
            if n > 1:
                return np.concatenate([self._run_tensor(batch_x[i:i + 1], 1) for i in range(n)], axis=0)
            return self._run_cpu(batch_x[:1])

    def _boxes(self, prob, scale, box_thresh: float | None = None):
        bitmap = (prob > self.thresh).astype(np.uint8)
        if not bitmap.any():
            return []
        import pyclipper
        bthresh = self.box_thresh if box_thresh is None else float(box_thresh)
        sy, sx = scale
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for contour in contours[:1000]:
            rect = cv2.minAreaRect(contour)
            if min(rect[1]) < 3:
                continue
            points = cv2.boxPoints(rect)
            x0, y0 = np.clip(np.floor(points.min(0)).astype(int), 0, None)
            x1 = min(int(np.ceil(points[:, 0].max())), prob.shape[1] - 1)
            y1 = min(int(np.ceil(points[:, 1].max())), prob.shape[0] - 1)
            roi_prob = prob[y0:y1 + 1, x0:x1 + 1]
            if float(roi_prob.max()) < bthresh:
                continue
            mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
            if cv2.mean(roi_prob, mask)[0] < bthresh:
                continue
            area, perimeter = cv2.contourArea(points), cv2.arcLength(points, True)
            if perimeter <= 0:
                continue
            offset = pyclipper.PyclipperOffset()
            offset.AddPath(points.astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            expanded = offset.Execute(area * self.unclip / perimeter)
            if not expanded:
                continue
            rect = cv2.minAreaRect(np.array(expanded[0], np.float32))
            if min(rect[1]) < 5:
                continue
            box = cv2.boxPoints(rect)
            box[:, 0] = np.clip(box[:, 0] * sx, 0, prob.shape[1] * sx)
            box[:, 1] = np.clip(box[:, 1] * sy, 0, prob.shape[0] * sy)
            out.append(box)
        return out

    def predict(self, images, batch_size: int | None = None, limit_side: int | None = None,
                box_thresh: float | None = None):
        items = images if isinstance(images, list) else [images]
        if not items:
            return []
        bs = max(1, int(batch_size or self.batch_size))
        if bs == 1 or len(items) == 1:
            results = []
            for image in items:
                x, scale, (rh, rw), _ = self._prep(image, limit_side=limit_side)
                prob = self._run_tensor(x[None], 1)[0, 0, :rh, :rw]
                results.append({"dt_polys": self._boxes(prob, scale, box_thresh=box_thresh)})
            return results

        # Group by input shape (pad_h, pad_w) to run true batches on GPU/CPU.
        is_dml = self.provider == "DmlExecutionProvider"
        is_gpu = is_dml or self.provider == "CUDAExecutionProvider"
        groups: dict[tuple[int, int, int, int], list[tuple[int, np.ndarray, tuple[float, float]]]] = {}
        for idx, image in enumerate(items):
            h, w = image.shape[:2]
            lim = self._eff_limit_side(h, w, limit_side)
            ratio = min(1.0, lim / max(h, w))
            rh = max(int(round(h * ratio / 32) * 32), 32)
            rw = max(int(round(w * ratio / 32) * 32), 32)
            pad_h, pad_w = _dml_det_canvas(rh, rw) if is_dml else (max(64, rh), max(64, rw))
            groups.setdefault((pad_h, pad_w, rh, rw), []).append((idx, image, (h / rh, w / rw)))

        results: list[dict | None] = [None] * len(items)
        for (pad_h, pad_w, rh, rw), group in groups.items():
            for off in range(0, len(group), bs):
                chunk = group[off:off + bs]
                n = len(chunk)
                alloc_n = _dml_batch_bucket(n) if (is_dml and n > 1) else n
                nhwc = np.empty((n, rh, rw, 3), dtype=np.float32)
                for k, (_, image, _) in enumerate(chunk):
                    ih, iw = image.shape[:2]
                    if rw != iw or rh != ih:
                        interp = cv2.INTER_AREA if (rw < iw or rh < ih) else cv2.INTER_LINEAR
                        nhwc[k] = cv2.resize(image, (rw, rh), interpolation=interp)
                    else:
                        nhwc[k] = image
                nhwc *= self.INV_SCALE
                nhwc += self.SHIFT
                if alloc_n == n and pad_h == rh and pad_w == rw:
                    batch_x = np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2))
                else:
                    batch_x = np.zeros((alloc_n, 3, pad_h, pad_w), dtype=np.float32)
                    batch_x[:n, :, :rh, :rw] = nhwc.transpose(0, 3, 1, 2)
                probs = self._run_tensor(batch_x, n)
                for (orig_idx, _, scale), prob in zip(chunk, probs):
                    results[orig_idx] = {"dt_polys": self._boxes(prob[0, :rh, :rw], scale, box_thresh=box_thresh)}
        return results


_ES_DOUBLE_PUNCT_RE = re.compile(r"i([¡¿])")
_ES_LEADING_I_UPPER_RE = re.compile(r"(^|[\s(\[\"«—-])i(?!(?:Phone|Pad|OS|Mac|Pod)\b)([A-ZÁÉÍÓÚÜÑ])")
_ES_LEADING_AMP_RE = re.compile(r"(^|[\s(\[\"«—-])&([a-záéíóúüñA-ZÁÉÍÓÚÜÑ])")
_ES_INTERROGATIVE_RE = re.compile(r"^(?:Qué|Quién(?:es)?|Cuál(?:es)?|Cómo|Dónde|Cuándo|Cuánto[as]?|Por\s+qué)\b", re.IGNORECASE)


def _fix_spanish_inverted_punct(text: str) -> str:
    """Fix common Latin CTC errors (`i¡` -> `¡`, `i`+Upper -> `¡`/`¿`, `&`+word -> `¿`/`¡`)."""
    if not text or ("i" not in text and "&" not in text):
        return text
    text = _ES_DOUBLE_PUNCT_RE.sub(r"\1", text)

    def _pick_mark(tail: str) -> str:
        q_pos = tail.find("?")
        e_pos = tail.find("!")
        if q_pos != -1 and (e_pos == -1 or q_pos < e_pos):
            return "¿"
        if e_pos != -1:
            return "¡"
        if _ES_INTERROGATIVE_RE.match(tail):
            return "¿"
        return "¡"

    if "i" in text:
        def _repl(m: re.Match[str]) -> str:
            prefix, first_upper = m.group(1), m.group(2)
            tail = text[m.end(2) - 1:]
            return f"{prefix}{_pick_mark(tail)}{first_upper}"
        text = _ES_LEADING_I_UPPER_RE.sub(_repl, text)

    if "&" in text:
        def _repl_amp(m: re.Match[str]) -> str:
            prefix, first_ch = m.group(1), m.group(2)
            tail = text[m.end(2) - 1:]
            if "?" not in tail and "!" not in tail and not _ES_INTERROGATIVE_RE.match(tail):
                return m.group(0)
            return f"{prefix}{_pick_mark(tail)}{first_ch}"
        text = _ES_LEADING_AMP_RE.sub(_repl_amp, text)
    return text


class OnnxRecognition:
    """CTC recognizer: height 48, proportional width with batches grouped by width."""

    def __init__(self, provider="CPUExecutionProvider", device_id: int = 0,
                 intra_threads: int | None = None, batch_size: int | None = None,
                 lang: str = "ch", model_kind: str | None = None, models_pref: str = "auto"):
        self.provider = provider
        self.device_id = int(device_id)
        self._intra_threads = intra_threads
        self.lang = normalize_lang(lang)
        self.model_kind = model_kind or rec_model_kind(self.lang, models_pref=models_pref)
        self._cpu_session = None
        self._cpu_lock = None
        self._cpu_input = None
        self._cpu_init_lock = threading.Lock()
        self._using_fp16 = False
        chosen_path = model_path(self.model_kind)
        if _use_fp16_rec(provider, self.model_kind):
            fp16_path = fp16_model_path(self.model_kind)
            if fp16_path != chosen_path:
                try:
                    self.session, self._run_lock = _session_with_lock(
                        fp16_path, provider, device_id=self.device_id, intra_threads=intra_threads
                    )
                    if provider in self.session.get_providers():
                        self._using_fp16 = True
                        chosen_path = fp16_path
                except Exception:
                    self._using_fp16 = False
        if not self._using_fp16:
            self.session, self._run_lock = _session_with_lock(
                chosen_path, provider, device_id=self.device_id, intra_threads=intra_threads
            )
        self.input = self.session.get_inputs()[0].name
        chars = self.session.get_modelmeta().custom_metadata_map["character"].splitlines()
        self.chars = ["blank"] + chars + [" "]
        default_bs = 16 if provider == "DmlExecutionProvider" else (32 if provider != "CPUExecutionProvider" else 8)
        self.batch_size = int(batch_size) if batch_size else default_bs

    @staticmethod
    def _prep_into(crop, dst: np.ndarray, width: int) -> None:
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.ndim == 3 and crop.shape[2] > 3:
            crop = crop[:, :, :3]
        h, w = crop.shape[:2]
        rw = min(width, max(1, int(math.ceil(48 * w / max(1, h)))))
        interp = cv2.INTER_AREA if h > 48 else (cv2.INTER_CUBIC if h < 48 else cv2.INTER_LINEAR)
        resized = cv2.resize(crop, (rw, 48), interpolation=interp).astype(np.float32)
        resized = resized * (1.0 / 127.5) - 1.0
        dst[:, :, :rw] = resized.transpose(2, 0, 1)

    def _decode(self, probs) -> list[dict]:
        results = []
        n_chars = len(self.chars)
        is_es = getattr(self, "lang", "") == "es"
        probs_arr = np.asarray(probs)
        idx_all = probs_arr.argmax(axis=2)
        conf_all = np.take_along_axis(probs_arr, idx_all[:, :, None], axis=2)[:, :, 0]
        for idx, conf in zip(idx_all, conf_all):
            keep = np.ones(len(idx), bool)
            keep[1:] = idx[1:] != idx[:-1]
            keep &= idx != 0
            text = "".join(self.chars[i] for i in idx[keep] if i < n_chars)
            if is_es and text:
                text = _fix_spanish_inverted_punct(text)
            results.append({"rec_text": text, "rec_score": float(conf[keep].mean()) if keep.any() else 0.0})
        return results

    def _run_cpu_crops(self, sub_crops) -> list[dict]:
        sess, lock, inp = _ensure_cpu_session(self, getattr(self, "model_kind", "rec"))
        ratio = max([320 / 48] + [c.shape[1] / max(1, c.shape[0]) for c in sub_crops])
        width = int(math.ceil(48 * ratio / 8) * 8)
        batch = np.zeros((len(sub_crops), 3, 48, width), np.float32)
        for k, c in enumerate(sub_crops):
            self._prep_into(c, batch[k], width)
        with lock:
            probs = sess.run(None, {inp: batch})[0]
        return self._decode(probs)

    def _run_batch(self, sub_crops) -> list[dict]:
        n = len(sub_crops)
        ratio = max([320 / 48] + [c.shape[1] / max(1, c.shape[0]) for c in sub_crops])
        width = int(math.ceil(48 * ratio / 8) * 8)
        is_dml = self.provider == "DmlExecutionProvider"
        is_cuda = self.provider == "CUDAExecutionProvider"
        if is_dml:
            width = _dml_rec_width(width)
            cap = _dml_rec_batch_cap(width, n)
            if n > cap:
                out: list[dict] = []
                for off in range(0, n, cap):
                    out.extend(self._run_batch(sub_crops[off:off + cap]))
                return out
        elif is_cuda:
            # In CUDA/cuDNN, bucketing widths to 160 px and batch sizes avoids plan recompilation.
            width = _dml_rec_width(width)
        batch_n = _dml_batch_bucket(n) if (is_dml or is_cuda) else n
        batch = np.zeros((batch_n, 3, 48, width), np.float32)
        for k, c in enumerate(sub_crops):
            self._prep_into(c, batch[k], width)
        try:
            with self._run_lock:
                probs = self.session.run(None, {self.input: batch})[0][:n]
            return self._decode(probs)
        except Exception as exc:
            if getattr(self, "_using_fp16", False) and self.provider == "CUDAExecutionProvider":
                # If cuDNN/GPU rejects FP16 for some shape, fall back quietly to exact FP32.
                print(f"CUDA FP16 rec failed ({_format_ort_error(exc)}); retrying in FP32",
                      file=sys.stderr, flush=True)
                self._using_fp16 = False
                self.session, self._run_lock = _session_with_lock(
                    model_path(self.model_kind),
                    self.provider,
                    device_id=self.device_id,
                    intra_threads=self._intra_threads,
                )
                self.input = self.session.get_inputs()[0].name
                with self._run_lock:
                    probs = self.session.run(None, {self.input: batch})[0][:n]
                return self._decode(probs)
            if not is_dml:
                raise
            print(f"DirectML rec failed ({_format_ort_error(exc)}); safe retry", file=sys.stderr, flush=True)
            if n > 1:
                out: list[dict] = []
                for crop in sub_crops:
                    out.extend(self._run_batch([crop]))
                return out
            return self._run_cpu_crops(sub_crops)

    def predict(self, crops, batch_size: int | None = None):
        if not crops:
            return []
        bs = max(1, int(batch_size or self.batch_size))
        if len(crops) <= bs:
            return self._run_batch(crops)

        # Sort by aspect ratio to minimize padding and speed up recognition.
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0]))
        results: list[dict | None] = [None] * len(crops)
        for off in range(0, len(order), bs):
            sub_idx = order[off:off + bs]
            sub_crops = [crops[i] for i in sub_idx]
            for orig_i, res in zip(sub_idx, self._run_batch(sub_crops)):
                results[orig_i] = res
        return results


def _cache_key() -> str:
    _ensure_cuda_dlls()
    import onnxruntime as ort
    from qiroocr.extraction.hardware import detect_hardware
    hw = detect_hardware()
    return json.dumps({
        "v": 3,
        "node": platform.node(),
        "cpus": os.cpu_count(),
        "ort": ort.__version__,
        "providers": ort.get_available_providers(),
        "adapters": hw.get("adapters", []),
    }, sort_keys=True)


def _load_cached_choice() -> tuple[str, int, dict] | None:
    try:
        data = json.loads(DEVICE_CACHE.read_text(encoding="utf-8"))
        if data.get("key") == _cache_key() and data.get("provider"):
            timings = dict(data.get("timings") or {})
            timings["device_id"] = int(data.get("device_id", 0))
            timings["cached"] = True
            return str(data["provider"]), int(data.get("device_id", 0)), timings
    except (OSError, ValueError, TypeError):
        pass
    return None


def _save_cached_choice(provider: str, device_id: int, timings: dict) -> None:
    tmp = DEVICE_CACHE.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        DEVICE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        clean_timings = {k: v for k, v in timings.items() if isinstance(v, (int, float, str, bool))}
        tmp.write_text(
            json.dumps({"key": _cache_key(), "provider": provider, "device_id": int(device_id),
                        "timings": clean_timings}, indent=1),
            encoding="utf-8",
        )
        tmp.replace(DEVICE_CACHE)
    except OSError:
        pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def pick_provider_ex(setting="auto", force_bench: bool = False) -> tuple[str, int, dict]:
    """``auto``: benchmark CPU and all DirectML/CUDA adapters with real batches, pick the
    fastest, and persist the choice in ``.cache/onnx-device.json``."""
    _ensure_cuda_dlls()
    import onnxruntime as ort
    from qiroocr.extraction.hardware import detect_hardware
    avail = ort.get_available_providers()
    n_adapters = max(1, min(4, len(detect_hardware().get("adapters") or []) or 2))
    forced_id = os.environ.get("QIRO_OCR_ONNX_DEVICE_ID", "").strip()
    if forced_id.isdigit() and setting in ("auto", "dml") and "DmlExecutionProvider" in avail:
        did = int(forced_id)
        return "DmlExecutionProvider", did, {"forced_device_id": did}
    if setting == "cpu":
        return "CPUExecutionProvider", 0, {}
    if setting == "cuda" and "CUDAExecutionProvider" in avail:
        return "CUDAExecutionProvider", 0, {}
    if setting == "dml":
        if "DmlExecutionProvider" not in avail:
            return "CPUExecutionProvider", 0, {}
        cached = None if force_bench else _load_cached_choice()
        if cached and cached[0] == "DmlExecutionProvider":
            return cached
        candidates = [("DmlExecutionProvider", did) for did in range(n_adapters)]
    else:
        if "CUDAExecutionProvider" not in avail and "DmlExecutionProvider" not in avail:
            return "CPUExecutionProvider", 0, {}
        cached = None if force_bench else _load_cached_choice()
        if cached and cached[0] in avail:
            return cached
        candidates = []
        if "CUDAExecutionProvider" in avail:
            candidates.append(("CUDAExecutionProvider", 0))
        if "DmlExecutionProvider" in avail:
            for did in range(n_adapters):
                candidates.append(("DmlExecutionProvider", did))
        candidates.append(("CPUExecutionProvider", 0))

    sample = np.full((116, 1380, 3), 40, np.uint8)
    cv2.putText(sample, "QIRO OCR 12345", (300, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 6)
    crops_det = [sample] * 16
    crops_rec = [sample[20:100, 250:1150]] * 8
    timings: dict[str, float | str | int] = {}
    best_choice: tuple[str, int] = ("CPUExecutionProvider", 0)
    best_time = float("inf")

    for provider, did in candidates:
        label = f"{provider}:{did}" if provider != "CPUExecutionProvider" else provider
        try:
            det = OnnxDetection(provider, device_id=did)
            if provider != "CPUExecutionProvider" and provider not in det.session.get_providers():
                break
            rec = OnnxRecognition(provider, device_id=did)
            # Warm up with the exact batch size: in DirectML, initial DX12 shader
            # compilation depends on shape and skewed the timing.
            det.predict(crops_det)
            rec.predict(crops_rec)
            t0 = time.perf_counter()
            det.predict(crops_det)
            rec.predict(crops_rec)
            elapsed = time.perf_counter() - t0
            per_crop = elapsed / 16.0
            timings[label] = round(per_crop, 5)
            if per_crop < best_time:
                best_time = per_crop
                best_choice = (provider, did)
        except Exception as exc:
            timings[label] = float("inf")
            timings[label + "_error"] = str(exc)
            if provider == "DmlExecutionProvider" and did > 0:
                break

    if setting == "dml" and best_time == float("inf"):
        return "DmlExecutionProvider", 0, timings
    timings["device_id"] = best_choice[1]
    _save_cached_choice(best_choice[0], best_choice[1], timings)
    return best_choice[0], best_choice[1], timings


def pick_provider(setting="auto"):
    """Compatibility helper: return ``(provider, timings)`` with ``timings['device_id']``."""
    provider, _, timings = pick_provider_ex(setting)
    return provider, timings
