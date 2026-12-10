"""Batched local OCR engine over keyframes (ONNX PP-OCRv5 GPU/CPU) and overlay cleanup."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import hashlib
import re
import threading

import cv2
import numpy as np

_SPACE_RE = re.compile(r"\s+")
_ENGINE_LOCK = threading.Lock()
_ENGINE_CACHE: dict[tuple[str, int], tuple] = {}


def release_engine_cache() -> int:
    """Drop cached OCR sessions; their GPU memory is freed once no running job still holds them."""
    with _ENGINE_LOCK:
        n = len(_ENGINE_CACHE)
        _ENGINE_CACHE.clear()
    if n:
        import gc
        gc.collect()
    return n


def _choose_provider(device: str = "auto") -> str:
    import qiroocr.extraction.onnx_ocr  # noqa: F401
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    want = str(device or "auto").strip().lower()
    if want == "cpu":
        return "CPUExecutionProvider"
    if want == "dml" and "DmlExecutionProvider" in avail:
        return "DmlExecutionProvider"
    if want in ("cuda", "gpu", "auto"):
        if "CUDAExecutionProvider" in avail:
            return "CUDAExecutionProvider"
        if "DmlExecutionProvider" in avail:
            return "DmlExecutionProvider"
    return "CPUExecutionProvider"


def _suppress_overlap_polys(polys, width: int, height: int, image: np.ndarray | None = None, pad_y: float = 0.13) -> list[tuple[int, int, int, int]]:
    """Convert polygons into row-ordered boxes while suppressing overlapping duplicate sub-boxes."""
    raw: list[list[float]] = []
    for p in polys or ():
        pts = np.asarray(p, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 3:
            continue
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        # Keep narrow single-character CJK boxes (w >= 8, h >= 14).
        if (x1 - x0) >= 8.0 and (y1 - y0) >= 14.0:
            raw.append([x0, y0, x1, y1])
        elif (x1 - x0) >= 4.0 and (y1 - y0) >= 6.0:
            raw.append([x0, y0, x1, y1])
    raw.sort(key=lambda b: b[0])

    # Horizontal overlap NMS and gap merging between words on the same visual line.
    lines: list[list[float]] = []
    for b in raw:
        bh = max(1.0, b[3] - b[1])
        bw = max(1.0, b[2] - b[0])
        merged = False
        for line in lines:
            lh = max(1.0, line[3] - line[1])
            lw = max(1.0, line[2] - line[0])
            max_h = max(lh, bh)
            ov_y = min(line[3], b[3]) - max(line[1], b[1])
            ov_x = min(line[2], b[2]) - max(line[0], b[0])
            cy_diff = abs(((line[1] + line[3]) * 0.5) - ((b[1] + b[3]) * 0.5))
            if ov_y > 0.45 * min(lh, bh) and ov_x > 0.50 * min(lw, bw):
                if ov_x >= 0.75 * min(lw, bw) and min(lh, bh) < 0.70 * max_h:
                    if bh < lh:
                        merged = True
                        break
                    line[:] = list(b)
                    merged = True
                    break
                line[:] = [min(line[0], b[0]), min(line[1], b[1]), max(line[2], b[2]), max(line[3], b[3])]
                merged = True
                break
            if (
                ov_y >= 0.70 * min(lh, bh)
                and ov_x >= 0.15 * min(lw, bw)
                and min(lh, bh) >= 0.45 * max_h
                and cy_diff <= 0.25 * max_h
            ):
                line[:] = [min(line[0], b[0]), min(line[1], b[1]), max(line[2], b[2]), max(line[3], b[3])]
                merged = True
                break
            gap_x = b[0] - line[2]
            if (
                ov_y > 0.5 * min(lh, bh)
                and -2.0 <= gap_x <= 1.45 * max_h
                and min(lh, bh) >= 0.65 * max_h
                and cy_diff <= 0.22 * max_h
            ):
                line[:] = [min(line[0], b[0]), min(line[1], b[1]), max(line[2], b[2]), max(line[3], b[3])]
                merged = True
                break
        if not merged:
            lines.append(list(b))

    gray = (image.max(axis=2) if image.ndim == 3 else image) if (image is not None and lines) else None
    pad_x = 0.25
    pad_x_wide = 0.48
    boxes: list[tuple[int, int, int, int]] = []
    for idx, (x0, y0, x1, y1) in enumerate(lines):
        h = max(1.0, y1 - y0)
        left = max(0, int(x0 - pad_x * h))
        right = min(width, int(round(x1 + pad_x * h)))
        w_left = max(0, int(x0 - pad_x_wide * h))
        w_right = min(width, int(round(x1 + pad_x_wide * h)))
        for j, (ox0, oy0, ox1, oy1) in enumerate(lines):
            if j == idx or min(y1, oy1) - max(y0, oy0) <= 0:
                continue
            if ox1 <= x0 + 2:
                mid = int(round((ox1 + x0) * 0.5))
                left = max(left, mid)
                w_left = max(w_left, mid)
            elif ox0 >= x1 - 2:
                mid = int(round((x1 + ox0) * 0.5))
                right = min(right, mid)
                w_right = min(w_right, mid)
        top = max(0, int(y0 - pad_y * h))
        bottom = min(height, int(round(y1 + pad_y * h)))
        if gray is not None and bottom > top:
            pad_v = max(2, (bottom - top) // 8)
            y_a = top + pad_v
            y_b = max(y_a + 1, bottom - pad_v)
            core = gray[y_a:y_b, left:max(left + 1, right)]
            thr = max(185.0, float(np.percentile(core, 95)) * 0.78) if core.size else 255.0
            if w_left < left:
                lw_patch = gray[y_a:y_b, w_left:left]
                if lw_patch.size and 0.05 <= float((lw_patch >= thr).mean()) <= 0.42:
                    left = w_left
            if w_right > right:
                rw_patch = gray[y_a:y_b, right:w_right]
                if rw_patch.size and 0.05 <= float((rw_patch >= thr).mean()) <= 0.42:
                    right = w_right
        boxes.append((left, top, max(left + 1, right), bottom))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


class FastKeyframeOcr:
    """Batched PP-OCRv5 detector + recognizer optimized for GPU or CPU/VPS."""

    def __init__(self, device: str = "auto", limit_side: int = 960, box_thresh: float = 0.45, det_batch: int | None = None, rec_batch: int = 32, lang: str = "ch") -> None:
        from qiroocr.extraction.hardware import detect_hardware
        from qiroocr.extraction.onnx_ocr import OnnxDetection, OnnxRecognition, normalize_lang, rec_model_kind

        self.device = str(device or "auto").lower()
        self.lang = normalize_lang(lang)
        self._is_latin = rec_model_kind(self.lang) in ("rec_latin", "rec_en")
        self._pad_y = 0.18 if self._is_latin else 0.13
        self.provider = _choose_provider(self.device)
        self.box_thresh = float(box_thresh)
        phys = max(1, int(detect_hardware().get("physical_cores", 4)))
        if self.provider == "CPUExecutionProvider":
            cv2.setNumThreads(1)
            self._cpu_workers = min(8, max(1, phys // 4))
            intra = max(2, min(6, phys // self._cpu_workers))
        else:
            self._cpu_workers = 1
            intra = None

        cache_key = (self.provider, int(limit_side), round(self.box_thresh, 3), int(self._cpu_workers), self.lang)
        with _ENGINE_LOCK:
            cached = _ENGINE_CACHE.get(cache_key)
            if cached is not None:
                self.provider, self._worker_pool = cached
                self.det, self.rec = self._worker_pool[0]
            else:
                det_bs = int(det_batch) if det_batch else (
                    32 if self.provider == "CUDAExecutionProvider" else (16 if self.provider != "CPUExecutionProvider" else 4)
                )
                eff_rec_bs = (
                    max(int(rec_batch), 64)
                    if self.provider == "CUDAExecutionProvider"
                    else (min(int(rec_batch), 8) if self.provider == "CPUExecutionProvider" else int(rec_batch))
                )
                try:
                    pool = [
                        (
                            OnnxDetection(
                                provider=self.provider,
                                limit_side=limit_side,
                                thresh=0.30,
                                box_thresh=self.box_thresh,
                                unclip=1.5,
                                intra_threads=intra,
                                batch_size=det_bs,
                            ),
                            OnnxRecognition(
                                provider=self.provider,
                                intra_threads=intra,
                                batch_size=eff_rec_bs,
                                lang=self.lang,
                            ),
                        )
                        for _ in range(self._cpu_workers)
                    ]
                except Exception:
                    self.provider = "CPUExecutionProvider"
                    self._cpu_workers = min(8, max(1, phys // 4))
                    intra = max(2, min(6, phys // self._cpu_workers))
                    pool = [
                        (
                            OnnxDetection(
                                provider="CPUExecutionProvider",
                                limit_side=limit_side,
                                thresh=0.30,
                                box_thresh=self.box_thresh,
                                unclip=1.5,
                                intra_threads=intra,
                                batch_size=4,
                            ),
                            OnnxRecognition(
                                provider="CPUExecutionProvider",
                                intra_threads=intra,
                                batch_size=rec_batch,
                                lang=self.lang,
                            ),
                        )
                        for _ in range(self._cpu_workers)
                    ]
                self._worker_pool = pool
                self.det, self.rec = self._worker_pool[0]
                _ENGINE_CACHE[cache_key] = (self.provider, self._worker_pool)
        self.limit_side = limit_side
        self._det_cache: OrderedDict[str, list[dict]] = OrderedDict()
        self._rec_cache: OrderedDict[str, tuple[str, float]] = OrderedDict()

    @staticmethod
    def _crop_sig(bgr: np.ndarray) -> str:
        small = cv2.resize(bgr, (48, 16), interpolation=cv2.INTER_AREA)
        return hashlib.blake2b(small.tobytes(), digest_size=12).hexdigest()

    @staticmethod
    def _frame_sig(bgr: np.ndarray) -> str:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        small = cv2.resize(gray, (64, 12), interpolation=cv2.INTER_AREA)
        return f"{bgr.shape[1]}x{bgr.shape[0]}:" + hashlib.blake2b(small.tobytes(), digest_size=12).hexdigest()

    def _run_rec_batch(self, unique_imgs: list[np.ndarray]) -> list[dict]:
        """Run recognition in batches sorted by width on CPU to avoid unnecessary padding."""
        worker_pool = getattr(self, "_worker_pool", None) or [(self.det, self.rec)]
        if self.provider != "CPUExecutionProvider":
            return self.rec.predict(unique_imgs)
        order = sorted(range(len(unique_imgs)), key=lambda idx_: unique_imgs[idx_].shape[1])
        sorted_imgs = [unique_imgs[idx_] for idx_ in order]
        if len(worker_pool) > 1 and len(sorted_imgs) >= len(worker_pool) * 2:
            k = min(len(worker_pool), len(sorted_imgs))
            chunks = [sorted_imgs[i::k] for i in range(k)]
            with ThreadPoolExecutor(max_workers=k) as pool:
                parts = list(pool.map(lambda it: it[0].predict(it[1]), [(worker_pool[i][1], chunks[i]) for i in range(k)]))
            rec_sorted: list[dict] = [{} for _ in range(len(sorted_imgs))]
            for i, part in enumerate(parts):
                for pos, rr in zip(range(i, len(sorted_imgs), k), part):
                    rec_sorted[pos] = rr
        else:
            rec_sorted = self.rec.predict(sorted_imgs)
        out = [{} for _ in range(len(unique_imgs))]
        for orig_i, rr in zip(order, rec_sorted):
            out[orig_i] = rr
        return out

    def read_crops_with_boxes(self, crops: list[np.ndarray]) -> list[list[dict]]:
        """Detect and recognize text boxes for each crop while deduplicating repeated frames."""
        if not crops:
            return []

        frame_sigs = [self._frame_sig(c) for c in crops]
        out: list[list[dict] | None] = [None] * len(crops)
        unique_det_sigs: list[str] = []
        unique_det_imgs: list[np.ndarray] = []
        sig_positions: dict[str, list[int]] = {}

        for idx, (crop, fsig) in enumerate(zip(crops, frame_sigs)):
            cached_words = self._det_cache.get(fsig)
            if cached_words is not None:
                self._det_cache.move_to_end(fsig)
                out[idx] = [dict(w) for w in cached_words]
                continue
            if fsig not in sig_positions:
                sig_positions[fsig] = []
                unique_det_sigs.append(fsig)
                unique_det_imgs.append(crop)
            sig_positions[fsig].append(idx)

        if unique_det_imgs:
            worker_pool = getattr(self, "_worker_pool", None) or [(self.det, self.rec)]
            if self.provider == "CPUExecutionProvider" and len(worker_pool) > 1 and len(unique_det_imgs) >= len(worker_pool) * 2:
                k = min(len(worker_pool), len(unique_det_imgs))
                chunks = [unique_det_imgs[i::k] for i in range(k)]
                with ThreadPoolExecutor(max_workers=k) as pool:
                    chunk_outs = list(pool.map(
                        lambda item: item[0].predict(item[1], limit_side=self.limit_side, box_thresh=self.box_thresh),
                        [(worker_pool[i][0], chunks[i]) for i in range(k)],
                    ))
                det_res: list[dict] = [{} for _ in range(len(unique_det_imgs))]
                for i, part in enumerate(chunk_outs):
                    for pos, dr in zip(range(i, len(unique_det_imgs), k), part):
                        det_res[pos] = dr
            else:
                det_res = self.det.predict(unique_det_imgs, limit_side=self.limit_side, box_thresh=self.box_thresh)
            crop_boxes: list[list[tuple[int, int, int, int]]] = []
            pending_rec: list[tuple[int, int, str, np.ndarray]] = []
            det_words: list[list[dict]] = []

            for u_idx, (crop, dr) in enumerate(zip(unique_det_imgs, det_res)):
                h, w = crop.shape[:2]
                boxes = _suppress_overlap_polys(dr.get("dt_polys") or (), w, h, image=crop, pad_y=getattr(self, "_pad_y", 0.13))
                crop_boxes.append(boxes)
                det_words.append([{} for _ in boxes])
                for box_idx, (x0, y0, x1, y1) in enumerate(boxes):
                    sub = crop[y0:y1, x0:x1]
                    if sub.size == 0:
                        det_words[u_idx][box_idx] = _box_dict("", 0.0, x0, y0, x1, y1)
                        continue
                    sig = f"{w}x{h}:{x1-x0}x{y1-y0}:" + self._crop_sig(sub)
                    cached_r = self._rec_cache.get(sig)
                    if cached_r is not None:
                        det_words[u_idx][box_idx] = _box_dict(cached_r[0], cached_r[1], x0, y0, x1, y1)
                    else:
                        pending_rec.append((u_idx, box_idx, sig, sub))

            if pending_rec:
                unique_r_sigs: list[str] = []
                unique_r_imgs: list[np.ndarray] = []
                seen_r: set[str] = set()
                for _ui, _bi, sig, sub in pending_rec:
                    if sig not in seen_r:
                        seen_r.add(sig)
                        unique_r_sigs.append(sig)
                        unique_r_imgs.append(sub)
                rec_out = self._run_rec_batch(unique_r_imgs)
                preds = {
                    sig: (str(r.get("rec_text") or "").strip(), float(r.get("rec_score") or 0.0))
                    for sig, r in zip(unique_r_sigs, rec_out)
                }
                for sig, val in preds.items():
                    if val[1] >= 0.85:
                        self._rec_cache[sig] = val
                        while len(self._rec_cache) > 4096:
                            self._rec_cache.popitem(last=False)
                for u_idx, box_idx, sig, _sub in pending_rec:
                    txt, conf = preds[sig]
                    x0, y0, x1, y1 = crop_boxes[u_idx][box_idx]
                    det_words[u_idx][box_idx] = _box_dict(txt, conf, x0, y0, x1, y1)

            for u_idx, fsig in enumerate(unique_det_sigs):
                clean_row = _dedup_word_echoes(det_words[u_idx])
                self._det_cache[fsig] = [dict(w) for w in clean_row]
                while len(self._det_cache) > 2048:
                    self._det_cache.popitem(last=False)
                for orig_idx in sig_positions[fsig]:
                    out[orig_idx] = [dict(w) for w in clean_row]

        return [row if row is not None else [] for row in out]

    def read_roi_texts(self, items: list[tuple[np.ndarray, tuple[int, int, int, int]]]) -> list[tuple[str, float]]:
        """Direct batched recognition over known bounding boxes (skips detector for max speed)."""
        if not items:
            return []
        out: list[tuple[str, float] | None] = [None] * len(items)
        pending_pos: list[int] = []
        pending_sigs: list[str] = []
        unique_sigs: list[str] = []
        unique_imgs: list[np.ndarray] = []
        seen: set[str] = set()
        for idx, (crop, bbox) in enumerate(items):
            if crop is None or crop.size == 0:
                out[idx] = ("", 0.0)
                continue
            ch, cw = crop.shape[:2]
            x0 = max(0, min(cw - 1, int(bbox[0])))
            y0 = max(0, min(ch - 1, int(bbox[1])))
            x1 = max(x0 + 1, min(cw, int(bbox[2])))
            y1 = max(y0 + 1, min(ch, int(bbox[3])))
            sub = crop[y0:y1, x0:x1]
            if sub.size == 0:
                out[idx] = ("", 0.0)
                continue
            sig = f"roi:{self.lang}:{x1-x0}x{y1-y0}:" + self._crop_sig(sub)
            cached = self._rec_cache.get(sig)
            if cached is not None:
                out[idx] = cached
                continue
            pending_pos.append(idx)
            pending_sigs.append(sig)
            if sig not in seen:
                seen.add(sig)
                unique_sigs.append(sig)
                unique_imgs.append(sub)
        if unique_imgs:
            rec_out = self._run_rec_batch(unique_imgs)
            preds = {
                sig: (str(r.get("rec_text") or "").strip(), float(r.get("rec_score") or 0.0))
                for sig, r in zip(unique_sigs, rec_out)
            }
            for sig, val in preds.items():
                if val[1] >= 0.85:
                    self._rec_cache[sig] = val
                    while len(self._rec_cache) > 4096:
                        self._rec_cache.popitem(last=False)
            for idx, sig in zip(pending_pos, pending_sigs):
                out[idx] = preds[sig]
        return [r if r is not None else ("", 0.0) for r in out]


def _box_dict(text: str, conf: float, x0: int, y0: int, x1: int, y1: int) -> dict:
    return {
        "text": text,
        "conf": float(conf),
        "x0": float(x0),
        "y0": float(y0),
        "x1": float(x1),
        "y1": float(y1),
        "cx": (x0 + x1) * 0.5,
        "cy": (y0 + y1) * 0.5,
        "w": float(max(1, x1 - x0)),
        "h": float(max(1, y1 - y0)),
    }


def _fold_compact(text: str) -> str:
    from qiroocr.extraction.postprocess import fold
    return fold(_SPACE_RE.sub("", text or ""))


def _dedup_word_echoes(words: list[dict]) -> list[dict]:
    if len(words) < 2:
        return words
    ordered = sorted(words, key=lambda b: (round(b["cy"] / max(6.0, 0.5 * b["h"])), b["x0"]))
    folded = [_fold_compact(w["text"]) for w in ordered]
    kept: list[dict] = []
    for i, cur in enumerate(ordered):
        cf = folded[i]
        drop = False
        if 1 <= len(cf) <= 4:
            for j, other in enumerate(ordered):
                if j == i:
                    continue
                ov_y = min(other["y1"], cur["y1"]) - max(other["y0"], cur["y0"])
                if ov_y <= 0.4 * min(other["h"], cur["h"]):
                    continue
                ov_x = min(other["x1"], cur["x1"]) - max(other["x0"], cur["x0"])
                if ov_x <= 0.25 * min(other["w"], cur["w"]):
                    continue
                of = folded[j]
                if len(of) < len(cf):
                    continue
                if len(of) == len(cf) and not (ov_x >= 0.75 * min(other["w"], cur["w"]) and i > j and of == cf):
                    continue
                if (
                    of.endswith(cf)
                    or of.startswith(cf)
                    or (ov_x >= 0.75 * cur["w"] and cf in of)
                    or (
                        ov_x >= 0.40 * min(other["w"], cur["w"])
                        and len(cf) >= 2
                        and (
                            SequenceMatcher(None, of[-len(cf):], cf, autojunk=False).ratio() >= 0.50
                            or SequenceMatcher(None, of[:len(cf)], cf, autojunk=False).ratio() >= 0.50
                        )
                    )
                ):
                    drop = True
                    break
        if not drop:
            kept.append(cur)
    return kept


def _weighted_median(vals_w: list[tuple[float, float]]) -> float:
    vals_w = sorted(vals_w, key=lambda item: item[0])
    total = sum(w for _, w in vals_w)
    acc = 0.0
    for val, w in vals_w:
        acc += w
        if acc * 2.0 >= total:
            return val
    return vals_w[-1][0]


def learn_static_overlays(segs, boxes_by_seg: list[list[dict]], fps: float) -> dict:
    """Learn primary text axes and detect recurring static labels/badges (corner, recap, or banner)."""
    fps = fps or 25.0
    h_vals: list[tuple[float, float]] = []
    cx_vals: list[tuple[float, float]] = []
    cy_vals: list[tuple[float, float]] = []
    total_w = 0.0
    for s, words in zip(segs, boxes_by_seg):
        valid = [b for b in words if b["text"]]
        if not valid:
            continue
        w = float(max(1, min(60, s.end - s.start + 1)))
        # Take the tallest/widest box per segment so small labels do not skew the median.
        main_b = max(valid, key=lambda b: (b["h"] * min(400.0, b["w"]), -abs(b["cy"])))
        h_vals.append((main_b["h"], w))
        cx_vals.append((main_b["cx"], w))
        cy_vals.append((main_b["cy"], w))
        total_w += w

    if total_w < 30.0 or not h_vals:
        return {"badges": [], "axis_x": None, "med_y": None, "med_h": None, "centered_zone": False}

    med_h = max(8.0, _weighted_median(h_vals))
    axis_x = _weighted_median(cx_vals)
    med_y = _weighted_median(cy_vals)
    on_axis = lambda b: b["x0"] <= axis_x + 1.5 * med_h and b["x1"] >= axis_x - 1.5 * med_h

    centered_w = sum(
        float(max(1, min(60, s.end - s.start + 1)))
        for s, words in zip(segs, boxes_by_seg)
        if any(b["text"] and on_axis(b) for b in words)
    )
    all_w = sum(
        float(max(1, min(60, s.end - s.start + 1)))
        for s, words in zip(segs, boxes_by_seg)
        if any(b["text"] for b in words)
    )

    # Boxes accompanying multiple distinct dialogue lines at repeated static coordinates.
    occ: dict[str, list[tuple[int, int, float, float, str]]] = {}
    for s, words in zip(segs, boxes_by_seg):
        valid = [b for b in words if b["text"]]
        if not valid:
            continue
        for b in valid:
            tf = _fold_compact(b["text"])
            if not (1 <= len(tf) <= 18):
                continue
            is_edge = (not on_axis(b)) or (abs(b["cy"] - med_y) > 0.60 * med_h) or (len(valid) >= 2 and b["h"] < 0.80 * med_h)
            if not is_edge and len(valid) < 2:
                continue
            partner = "".join(_fold_compact(o["text"]) for o in valid if o is not b)
            occ.setdefault(tf, []).append((s.start, s.end, b["cx"], b["cy"], partner))

    tol_xy = max(18.0, 1.5 * med_h)
    badges: list[tuple[str, float, float]] = []
    for tf, hits in occ.items():
        if len(hits) < 3:
            continue
        clusters: list[list[tuple[int, int, float, float, str]]] = []
        for item in hits:
            for cl in clusters:
                mx = sum(h[2] for h in cl) / len(cl)
                my = sum(h[3] for h in cl) / len(cl)
                if abs(item[2] - mx) <= tol_xy and abs(item[3] - my) <= tol_xy:
                    cl.append(item)
                    break
            else:
                clusters.append([item])
        for cl in clusters:
            partners = {h[4] for h in cl if h[4]}
            span_s = (max(h[1] for h in cl) - min(h[0] for h in cl) + 1) / fps
            if (len(partners) >= 3 and span_s >= 4.0) or len(partners) >= 4 or (len(cl) >= 5 and len(partners) >= 2):
                mx = sum(h[2] for h in cl) / len(cl)
                my = sum(h[3] for h in cl) / len(cl)
                badges.append((tf, mx, my))

    return {
        "badges": badges,
        "axis_x": axis_x,
        "med_y": med_y,
        "med_h": med_h,
        "tol_xy": tol_xy,
        "centered_zone": bool(all_w > 0 and (centered_w / all_w) >= 0.85),
    }


def filter_frame_boxes(words: list[dict], overlay_model: dict) -> list[dict]:
    """Filter static badges and lateral/tiny scene boxes using the learned overlay model."""
    badges = overlay_model.get("badges") or []
    axis_x = overlay_model.get("axis_x")
    med_h = overlay_model.get("med_h") or 30.0
    med_y = overlay_model.get("med_y")
    tol_xy = overlay_model.get("tol_xy") or 36.0
    centered_zone = bool(overlay_model.get("centered_zone"))

    kept: list[dict] = []
    for b in words:
        tf = _fold_compact(b["text"])
        if not tf:
            continue
        is_badge = False
        for btf, bx, by in badges:
            if abs(b["cx"] - bx) <= tol_xy and abs(b["cy"] - by) <= tol_xy:
                if tf == btf or (len(tf) >= 2 and len(btf) >= 2 and SequenceMatcher(None, tf, btf, autojunk=False).ratio() >= 0.78):
                    is_badge = True
                    break
        if is_badge:
            continue
        if med_h >= 24.0:
            if b["h"] < 0.48 * med_h:
                continue
            if med_y is not None and b["h"] < 0.72 * med_h and abs(b["cy"] - med_y) > 0.55 * med_h:
                continue
        if centered_zone and axis_x is not None:
            on_ax = b["x0"] <= axis_x + 2.8 * med_h and b["x1"] >= axis_x - 2.8 * med_h
            if not on_ax and b["h"] < 0.85 * med_h:
                continue
            giant_centered = (
                abs(b["cx"] - axis_x) <= 1.8 * med_h
                and b["x0"] <= axis_x + 1.1 * med_h
                and b["x1"] >= axis_x - 1.1 * med_h
            )
            on_ax_tight = b["x0"] <= axis_x + 1.8 * med_h and b["x1"] >= axis_x - 1.8 * med_h
            if b["h"] > 1.35 * med_h and not (on_ax_tight and giant_centered):
                continue
        kept.append(b)
    if centered_zone and axis_x is not None and len(kept) >= 2:
        anchored = [
            b for b in kept
            if b["x0"] <= axis_x + 1.8 * med_h and b["x1"] >= axis_x - 1.8 * med_h
        ]
        if anchored:
            min_gap = 1.8 * med_h
            filtered: list[dict] = []
            for b in kept:
                on_ax = b["x0"] <= axis_x + 2.8 * med_h and b["x1"] >= axis_x - 2.8 * med_h
                tf = _fold_compact(b["text"])
                if not on_ax and len(tf) <= 2:
                    too_far = all(
                        max(b["x0"] - a["x1"], a["x0"] - b["x1"]) > min_gap
                        for a in anchored
                    )
                    if too_far:
                        continue
                filtered.append(b)
            kept = filtered
    return kept


def _foreign_only_box(text: str, profile) -> bool:
    from qiroocr.cleanup.language import is_neutral, script_of
    letters = [c for c in (text or "") if not is_neutral(c)]
    return bool(letters) and all(script_of(c) not in profile for c in letters)


def _drop_foreign_scene_boxes(valid: list[dict], lang: str, conf_thresh: float) -> list[dict]:
    """Discard boxes in another script (logos/side noise) not flanked by dialogue on the same line."""
    if not valid:
        return valid
    from qiroocr.cleanup.language import profile_for
    scripts = profile_for(lang or "ch")
    if not scripts or "latin" in scripts:
        return valid
    foreign = [_foreign_only_box(b["text"], scripts) for b in valid]
    if not any(foreign):
        return valid
    anchors = [b for b, is_f in zip(valid, foreign) if not is_f and b["conf"] >= conf_thresh]
    kept: list[dict] = []
    for b, is_f in zip(valid, foreign):
        if is_f:
            h = max(1.0, b["h"])
            same_line = [a for a in anchors if min(b["y1"], a["y1"]) - max(b["y0"], a["y0"]) >= 0.5 * h]
            left = any(a["x1"] <= b["x0"] + 0.5 * h for a in same_line)
            right = any(a["x0"] >= b["x1"] - 0.5 * h for a in same_line)
            if not (left and right):
                continue
        kept.append(b)
    return kept


def join_boxes_to_text(
    words: list[dict],
    shape: tuple[int, ...] | None = None,
    *,
    lang: str = "ch",
    conf_thresh: float = 0.72,
) -> tuple[str, float, list[dict], tuple[int, int, int, int]]:
    """Group clean boxes into ordered lines, computing text, minimum confidence, and safe bbox."""
    eff_conf = min(conf_thresh, 0.65) if str(lang or "ch").lower() in ("es", "en", "fr", "german", "de", "it", "pt", "latin") else conf_thresh
    valid = [b for b in words if b["text"] and float(b.get("conf", 0.0)) >= eff_conf]
    valid = _drop_foreign_scene_boxes(valid, lang, eff_conf)
    if not valid:
        h = int(shape[0]) if shape else 96
        w = int(shape[1]) if shape else 384
        return "", 0.0, [], (0, 0, w, h)

    valid.sort(key=lambda b: (b["cy"], b["x0"]))
    rows: list[list[dict]] = []
    for b in valid:
        placed = False
        for r in rows:
            ref_cy = sum(x["cy"] for x in r) / len(r)
            ref_h = max(x["h"] for x in r)
            if abs(b["cy"] - ref_cy) <= 0.55 * max(ref_h, b["h"]):
                r.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    lines_txt = []
    line_meta = []
    for r in rows:
        r.sort(key=lambda b: b["x0"])
        txt = " ".join(b["text"] for b in r)
        lines_txt.append(txt)
        line_meta.append({
            "text": txt,
            "cy": sum(b["cy"] for b in r) / len(r),
            "h": max(b["h"] for b in r),
        })

    min_conf = min(b["conf"] for b in valid)
    x0 = max(0, int(min(b["x0"] for b in valid)) - 8)
    y0 = max(0, int(min(b["y0"] for b in valid)) - 6)
    x1 = int(max(b["x1"] for b in valid)) + 8
    y1 = int(max(b["y1"] for b in valid)) + 6
    if shape:
        y1 = min(int(shape[0]), y1)
        x1 = min(int(shape[1]), x1)
    return "\n".join(lines_txt), float(min_conf), line_meta, (x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))


def clean_segment_boxes(segs, boxes_by_seg: list[list[dict]], fps: float, *, lang: str = "ch", conf_thresh: float = 0.72) -> dict:
    """Learn and clean badges/credits across all segments and rebuild text, bbox, and confidence."""
    overlay_model = learn_static_overlays(segs, boxes_by_seg, fps)
    for s, words in zip(segs, boxes_by_seg):
        clean_words = filter_frame_boxes(words, overlay_model)
        shape = s.crops[s.best].shape if s.best in s.crops else None
        txt, conf, lmeta, bbox = join_boxes_to_text(clean_words, shape=shape, lang=lang, conf_thresh=conf_thresh)
        s.text = txt
        s.lines = lmeta
        setattr(s, "local_conf", conf)
        if clean_words and txt:
            s.bbox = bbox
    return overlay_model
