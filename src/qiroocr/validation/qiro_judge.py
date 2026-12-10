"""QiroJudge Vision: ultra-lightweight ONNX replacement (~4 MB) for OneJev.

Combines the multi-head neural network ``qiro_judge_vision.onnx`` (text presence, dialogue/sign/empty
classification, and language) with CTC character scoring using ONNX (``PP-OCRv5_rec_server.onnx``)
to break ties among candidates at <1 ms/crop latency.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any

import cv2
import numpy as np

from .client import ValidationUnavailable
from .language import LANGUAGES

_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_MODEL = _ROOT / "models" / "qiro_judge_vision.onnx"
_DEFAULT_META = _ROOT / "models" / "qiro_judge_vision.json"

_KIND_LABELS = ("dialogue", "sign", "empty")
_LANG_LABELS = ("chinese", "english", "mixed", "empty")
_WS_RE = re.compile(r"\s+")

_SHARED_LOCK = threading.Lock()
_SHARED_REC_LOCK = threading.Lock()
_SHARED_VISION: "QiroJudgeVision | None" = None
_SHARED_RECS: dict[str, Any] = {}
_SHARED_REC_TRIED: set[str] = set()
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")  # Latin characters


@dataclass(slots=True)
class JudgePrediction:
    has_text: float
    kind: str
    kind_probability: float
    kind_probs: tuple[float, float, float]
    lang: str
    lang_probability: float
    lang_probs: dict[str, float]
    embedding: np.ndarray | None = None


def _normalize_match(text: str) -> str:
    return _WS_RE.sub("", (text or "").strip()).lower()


def _tighten_subtitle_band(bgr: np.ndarray) -> np.ndarray:
    """Crop empty top/bottom bands to improve single-line CTC recognition."""
    if bgr is None or bgr.size == 0 or bgr.shape[0] < 24:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    row_energy = np.abs(gx).mean(axis=1)
    peak = float(row_energy.max()) if row_energy.size else 0.0
    if peak < 6.0:
        return bgr
    active = np.where(row_energy >= peak * 0.22)[0]
    if active.size == 0:
        return bgr
    pad = max(4, bgr.shape[0] // 14)
    y0 = max(0, int(active[0]) - pad)
    y1 = min(bgr.shape[0], int(active[-1]) + 1 + pad)
    if (y1 - y0) < max(16, int(bgr.shape[0] * 0.25)):
        return bgr
    return bgr[y0:y1]


def _pick_providers(device: str = "auto") -> list[Any]:
    import onnxruntime as ort
    avail = set(ort.get_available_providers())
    want = str(device or "auto").lower()
    # QiroJudge Vision (~4 MB) runs in <1 ms/crop on CPU without VRAM and avoids DirectML conflicts.
    if want == "cuda" and "CUDAExecutionProvider" in avail:
        return [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _get_shared_rec(device: str = "auto", lang: str = "ch"):
    from qiroocr.extraction.onnx_ocr import OnnxRecognition, model_path, pick_provider_ex, rec_model_kind
    kind = rec_model_kind(lang)
    dev_key = "cpu" if str(device or "auto").lower() == "cpu" else "gpu"
    cache_key = (kind, dev_key)
    with _SHARED_LOCK:
        if cache_key in _SHARED_REC_TRIED:
            return _SHARED_RECS.get(cache_key)
        _SHARED_REC_TRIED.add(cache_key)
        try:
            if not model_path(kind).is_file():
                return None
            provider, did = ("CPUExecutionProvider", 0)
            if dev_key != "cpu":
                try:
                    provider, did, _ = pick_provider_ex(str(device or "auto").lower())
                except Exception:
                    provider, did = ("CPUExecutionProvider", 0)
            try:
                rec = OnnxRecognition(provider=provider, device_id=did, lang=lang, model_kind=kind)
            except Exception:
                if provider == "CPUExecutionProvider":
                    raise
                rec = OnnxRecognition(provider="CPUExecutionProvider", device_id=0, lang=lang, model_kind=kind)
            _SHARED_RECS[cache_key] = rec
        except Exception:
            _SHARED_RECS[cache_key] = None
        return _SHARED_RECS.get(cache_key)


def _infer_rec_lang(candidates: list[str], language: Any, cfg: dict) -> str:
    from qiroocr.extraction.onnx_ocr import normalize_lang
    if isinstance(language, str) and language.strip():
        return normalize_lang(language)
    joined = " ".join(candidates or [])
    if any(c in "áéíóúüñÁÉÍÓÚÜÑ¿¡ªº" for c in joined):
        return "es"
    if _CJK_CHAR_RE.search(joined):
        return "ch"
    cfg_lang = str((cfg or {}).get("lang") or "").strip().lower()
    if cfg_lang and cfg_lang not in ("auto",):
        return normalize_lang(cfg_lang)
    exp = str((cfg or {}).get("expected_languages") or "").strip().lower()
    if exp in ("es", "es_en", "latin"):
        return "es"
    if exp == "en":
        return "en"
    if _LATIN_CHAR_RE.search(joined):
        return "es"
    return "ch"


class QiroJudgeVision:
    """ONNX Runtime wrapper for ``models/qiro_judge_vision.onnx``."""

    def __init__(
        self,
        model_path: Path | None = None,
        meta_path: Path | None = None,
        device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path or _DEFAULT_MODEL)
        self.meta_path = Path(meta_path or _DEFAULT_META)
        self.device = device
        self._lock = threading.Lock()
        self._session = None
        self._input_name = "images"
        self.input_w = 384
        self.input_h = 96
        self.version = 1
        self.kind_labels = _KIND_LABELS
        self.lang_labels = _LANG_LABELS
        self.default_presence_threshold = 0.5
        self._signature = ""
        self._load_meta()

    def _load_meta(self) -> None:
        if self.meta_path.is_file():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.version = int(meta.get("version", 1))
                self.input_w = int(meta.get("input_width", 384))
                self.input_h = int(meta.get("input_height", 96))
                self.kind_labels = tuple(meta.get("kind_labels", _KIND_LABELS))
                self.lang_labels = tuple(meta.get("lang_labels", _LANG_LABELS))
                self.default_presence_threshold = float(meta.get("default_presence_threshold", 0.5))
            except Exception:
                pass
        if self.model_path.is_file():
            st = self.model_path.stat()
            self._signature = hashlib.sha256(
                f"qirojudge:v{self.version}:{self.model_path.name}:{st.st_size}:{st.st_mtime_ns}".encode()
            ).hexdigest()
        else:
            self._signature = "qirojudge:missing"

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    @property
    def signature(self) -> str:
        return self._signature

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            if not self.model_path.is_file():
                raise ValidationUnavailable(
                    f"QiroJudge Vision model not found at {self.model_path}"
                )
            import onnxruntime as ort
            providers = _pick_providers(self.device)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.log_severity_level = 3
            if providers == ["CPUExecutionProvider"]:
                from qiroocr.extraction.hardware import detect_hardware
                phys = max(1, int(detect_hardware().get("physical_cores", 4)))
                opts.intra_op_num_threads = max(1, min(8, phys))
                opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=providers,
            )
            self._input_name = sess.get_inputs()[0].name
            self._session = sess

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
        elif bgr.ndim == 3 and bgr.shape[2] > 3:
            bgr = bgr[:, :, :3]
        h, w = bgr.shape[:2]
        interp = cv2.INTER_AREA if (w > self.input_w or h > self.input_h) else cv2.INTER_LINEAR
        resized = cv2.resize(bgr, (self.input_w, self.input_h), interpolation=interp) if (w != self.input_w or h != self.input_h) else bgr
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        arr = (rgb.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
        return np.ascontiguousarray(arr)

    def predict_batch(self, images: list[np.ndarray], batch_size: int = 32) -> list[JudgePrediction]:
        if not images:
            return []
        self._ensure_session()
        assert self._session is not None
        out: list[JudgePrediction] = []
        bs = max(1, int(batch_size))
        ih, iw = self.input_h, self.input_w
        for start in range(0, len(images), bs):
            chunk = images[start:start + bs]
            nhwc = np.empty((len(chunk), ih, iw, 3), dtype=np.float32)
            for k, bgr in enumerate(chunk):
                if bgr.ndim == 2:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
                elif bgr.ndim == 3 and bgr.shape[2] > 3:
                    bgr = bgr[:, :, :3]
                h, w = bgr.shape[:2]
                if w != iw or h != ih:
                    interp = cv2.INTER_AREA if (w > iw or h > ih) else cv2.INTER_LINEAR
                    bgr = cv2.resize(bgr, (iw, ih), interpolation=interp)
                nhwc[k] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            nhwc *= (1.0 / 255.0)
            tensor = np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2))
            with self._lock:
                raw_out = self._session.run(None, {self._input_name: tensor})
            has_arr, kind_arr, lang_arr = raw_out[0], raw_out[1], raw_out[2]
            emb_arr = raw_out[3] if len(raw_out) > 3 else [None] * len(chunk)
            for ht, kp, lp, emb in zip(has_arr, kind_arr, lang_arr, emb_arr):
                kp_list = [float(x) for x in kp]
                lp_list = [float(x) for x in lp]
                k_idx = int(np.argmax(kp_list))
                l_idx = int(np.argmax(lp_list))
                kind = self.kind_labels[k_idx] if k_idx < len(self.kind_labels) else "dialogue"
                lang = self.lang_labels[l_idx] if l_idx < len(self.lang_labels) else "chinese"
                lang_map = {k: 0.0 for k in LANGUAGES}
                for lbl, val in zip(self.lang_labels, lp_list):
                    lang_map[lbl] = round(val, 6)
                emb_vec = np.asarray(emb, dtype=np.float32) if emb is not None else None
                out.append(
                    JudgePrediction(
                        has_text=float(ht),
                        kind=kind,
                        kind_probability=float(kp_list[k_idx]),
                        kind_probs=(kp_list[0], kp_list[1], kp_list[2]),
                        lang=lang,
                        lang_probability=float(lp_list[l_idx]),
                        lang_probs=lang_map,
                        embedding=emb_vec,
                    )
                )
        return out


def get_shared_judge(device: str = "auto") -> QiroJudgeVision:
    global _SHARED_VISION
    with _SHARED_LOCK:
        if _SHARED_VISION is None:
            _SHARED_VISION = QiroJudgeVision(device=device)
        return _SHARED_VISION


def _decode_image(image: Any) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    if isinstance(image, (str, Path)):
        arr = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            return arr
    if isinstance(image, (bytes, bytearray)):
        arr = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            return arr
    raise ValidationUnavailable("Invalid image for QiroJudge Vision")


def _select_text(
    candidates: list[str],
    pred: JudgePrediction,
    rec_text: str,
    rec_conf: float,
    presence_thr: float,
) -> tuple[str, float]:
    """Select the candidate best supported by the CTC recognizer and vision network."""
    if not candidates or pred.has_text < presence_thr or (pred.kind == "empty" and pred.kind_probability >= 0.78):
        return "", 0.0

    norm_rec = _normalize_match(rec_text)
    if len(candidates) == 1:
        cand = candidates[0]
        if not norm_rec:
            return cand, round(min(0.999, float(pred.has_text)), 4)
        sim = SequenceMatcher(None, norm_rec, _normalize_match(cand)).ratio()
        prob = 0.55 * float(pred.has_text) + 0.45 * (0.65 * sim + 0.35 * float(rec_conf))
        if (
            rec_conf >= 0.94
            and 0.50 <= sim < 1.0
            and len(norm_rec) == len(_normalize_match(cand))
            and len(norm_rec) >= 2
        ):
            return rec_text.strip(), round(min(0.999, max(prob, float(rec_conf))), 4)
        return cand, round(min(0.999, prob), 4)

    best_cand = candidates[0]
    best_rank = -1.0
    best_raw = 0.0
    for idx, cand in enumerate(candidates):
        nc = _normalize_match(cand)
        if norm_rec and nc:
            sim = SequenceMatcher(None, norm_rec, nc).ratio()
            raw_score = 0.72 * sim + 0.28 * float(rec_conf)
            rank_score = raw_score + (0.02 if idx == 0 else 0.0)
        else:
            raw_score = 0.80 * float(pred.has_text)
            rank_score = (0.85 if idx == 0 else 0.75) * float(pred.has_text)
        if rank_score > best_rank:
            best_rank = rank_score
            best_raw = raw_score
            best_cand = cand
    prob = min(0.999, max(float(pred.has_text) * 0.75, best_raw))
    return best_cand, round(prob, 4)


class QiroJudgeClient:
    """OneJevClient-compatible local client backed by QiroJudge Vision ONNX."""

    def __init__(self, cfg: dict | None = None, is_cancelled=None) -> None:
        self.is_cancelled = is_cancelled
        self.cfg = cfg or {}
        self.backend = "qirojudge"
        device = str(self.cfg.get("device") or "auto").lower()
        model_path = self.cfg.get("qirojudge_model")
        meta_path = self.cfg.get("qirojudge_meta")
        self._vision = (
            QiroJudgeVision(Path(model_path), Path(meta_path) if meta_path else None, device=device)
            if model_path
            else get_shared_judge(device=device)
        )
        self.model = f"QiroJudge-Vision-v{self._vision.version}"
        self.signature = self._vision.signature
        self.cache = _ROOT / (self.cfg.get("cache_dir") or ".cache/qirojudge")
        self.cache.mkdir(parents=True, exist_ok=True)
        self._use_rec_scorer = bool(self.cfg.get("use_rec_scorer", True))
        self._rec = _get_shared_rec(device=device, lang=str(self.cfg.get("lang") or "ch")) if self._use_rec_scorer else None

    def ping(self) -> str:
        if not self._vision.available:
            raise ValidationUnavailable(
                f"QiroJudge Vision not found at {self._vision.model_path}",
                unreachable=True,
            )
        self._vision._ensure_session()
        return self.model

    def _cache_key(self, bgr: np.ndarray, candidates: list[str], language: str | None) -> str:
        arr = np.ascontiguousarray(bgr)
        h, w = arr.shape[:2]
        img_digest = hashlib.blake2b(arr.data, digest_size=16).hexdigest()
        payload = json.dumps(
            {
                "sig": self.signature,
                "candidates": candidates,
                "language": bool(language),
                "shape": [h, w],
                "img_sha": img_digest,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build_decision(
        self,
        pred: JudgePrediction,
        candidates: list[str],
        rec_text: str,
        rec_conf: float,
        cache_key: str,
        language: str | None,
    ) -> dict:
        presence_thr = float(self.cfg.get("presence_threshold", self._vision.default_presence_threshold))
        eff_pred = pred
        norm_rec = _normalize_match(rec_text)
        has_cjk_rec = any("\u4e00" <= c <= "\u9fff" for c in norm_rec)
        has_alpha_rec = any(c.isalpha() for c in norm_rec)
        # Do not rescue 1-2 character punctuation/digit flashes lacking letters or CJK characters.
        if candidates and norm_rec and rec_conf >= 0.85 and (has_cjk_rec or (has_alpha_rec and len(norm_rec) >= 2) or len(norm_rec) >= 3):
            best_sim = max(SequenceMatcher(None, norm_rec, _normalize_match(c)).ratio() for c in candidates if _normalize_match(c)) if any(_normalize_match(c) for c in candidates) else 0.0
            if best_sim >= 0.78:
                boosted_ht = max(float(pred.has_text), min(0.99, 0.90 * float(rec_conf)))
                eff_kind = "dialogue" if pred.kind == "empty" else pred.kind
                eff_kprob = max(float(pred.kind_probability), 0.72) if pred.kind == "empty" else float(pred.kind_probability)
                eff_pred = JudgePrediction(
                    has_text=boosted_ht,
                    kind=eff_kind,
                    kind_probability=eff_kprob,
                    kind_probs=pred.kind_probs,
                    lang=pred.lang,
                    lang_probability=pred.lang_probability,
                    lang_probs=pred.lang_probs,
                    embedding=pred.embedding,
                )
        selected, reading_prob = _select_text(candidates, eff_pred, rec_text, rec_conf, presence_thr)
        out = {
            "has_text": round(float(eff_pred.has_text), 4),
            "text": selected,
            "reading_probability": float(reading_prob),
            "kind": eff_pred.kind,
            "kind_probability": round(float(eff_pred.kind_probability), 4),
            "model": self.model,
            "cache_key": cache_key,
            "language_asked": bool(language),
        }
        if language:
            out["language"] = eff_pred.lang
            out["language_probability"] = round(float(eff_pred.lang_probability), 4)
            out["language_probabilities"] = dict(eff_pred.lang_probs)
        return out

    def inspect_batch(self, items: list[tuple[Any, list[str], str | None]]) -> list[dict]:
        """Evaluate a full batch [(image, candidates, language), ...] using ONNX batching."""
        if not items:
            return []
        results: list[dict | None] = [None] * len(items)
        pending: list[tuple[int, np.ndarray, list[str], str | None, str, Path]] = []

        for idx, (image, candidates, language) in enumerate(items):
            if self.is_cancelled and self.is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                raise ExtractionCancelled()
            bgr = _decode_image(image)
            cands = list(candidates or [])
            key = self._cache_key(bgr, cands, language)
            cache_file = self.cache / f"{key}.json"
            if cache_file.exists():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    cached["cache_key"] = key
                    results[idx] = cached
                    continue
                except Exception:
                    pass
            pending.append((idx, bgr, cands, language, key, cache_file))

        if not pending:
            return [r for r in results if r is not None]

        preds = self._vision.predict_batch([p[1] for p in pending])
        need_rec_by_lang: dict[str, list[tuple[int, np.ndarray]]] = {}
        if self._use_rec_scorer:
            for k, (p, pred) in enumerate(zip(pending, preds)):
                if p[2] and (len(p[2]) >= 2 or 0.08 <= pred.has_text < 0.70):
                    rec_lang = _infer_rec_lang(p[2], p[3], self.cfg)
                    need_rec_by_lang.setdefault(rec_lang, []).append((k, _tighten_subtitle_band(p[1])))
        rec_by_pos: dict[int, tuple[str, float]] = {}
        for rec_lang, items_for_lang in need_rec_by_lang.items():
            rec_engine = _get_shared_rec(device=str(self.cfg.get("device") or "auto").lower(), lang=rec_lang)
            if rec_engine is None:
                continue
            try:
                with _SHARED_REC_LOCK:
                    rec_out = rec_engine.predict([crop for _, crop in items_for_lang])
                for (k, _), item in zip(items_for_lang, rec_out):
                    rec_by_pos[k] = (
                        str(item.get("rec_text") or ""),
                        float(item.get("rec_score") or 0.0),
                    )
            except Exception:
                pass

        for k, ((orig_idx, _bgr, cands, language, key, cache_file), pred) in enumerate(zip(pending, preds)):
            rec_text, rec_conf = rec_by_pos.get(k, ("", 0.0))
            decision = self._build_decision(pred, cands, rec_text, rec_conf, key, language)
            try:
                cache_file.write_text(json.dumps(decision, ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
            results[orig_idx] = decision

        return [r for r in results if r is not None]

    def inspect(self, image, candidates, language=None) -> dict:
        return self.inspect_batch([(image, list(candidates or []), language)])[0]
