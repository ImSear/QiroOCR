"""Paddle / ONNX OCR: fast batched inference (in-process with ONNX or isolated in a Paddle subprocess)."""
from __future__ import annotations

import contextlib
import gc
import hashlib
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
from importlib.metadata import version


def normalize_output(raw):
    """Normalize Paddle 2/3 to one list of [polygon, (text, confidence)] per image."""
    if raw is None:
        return [[]]
    if isinstance(raw, dict):
        raw = [raw]
    images = []
    for item in raw:
        if item is None:
            images.append([])
        elif isinstance(item, dict):
            result = item.get("res", item)
            polys = result.get("rec_polys", result.get("dt_polys", []))
            texts, scores = result.get("rec_texts", []), result.get("rec_scores", [])
            if not (len(polys) == len(texts) == len(scores)):
                raise ValueError("Paddle returned mismatched text, boxes, and scores")
            images.append([[[[float(x), float(y)] for x, y in p], (str(t), float(s))]
                           for p, t, s in zip(polys, texts, scores)])
        else:
            images.append(item)
    return images or [[]]


def diagnose(mode="auto"):
    import paddle
    mode = ("gpu" if mode else "cpu") if isinstance(mode, bool) else mode
    if mode not in ("auto", "gpu", "cpu"):
        raise ValueError(f"Unknown device: {mode}")
    available = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    if mode == "gpu" and not available:
        raise RuntimeError("GPU requested but Paddle has no CUDA/GPU support. Run setup_gpu.ps1.")
    device = "gpu:0" if available and mode != "cpu" else "cpu"
    paddle.set_device(device)
    value = paddle.to_tensor([1.0, 2.0])
    if float((value * value).sum().numpy()) != 5.0:
        raise RuntimeError("Device check failed")
    name = paddle.device.cuda.get_device_name(0) if device != "cpu" else "CPU"
    return {"device": device, "name": name, "paddle": paddle.__version__,
            "note": "Automatic: CPU (CUDA unavailable)" if mode == "auto" and not available else ""}


MOBILE_LANGS = {
    "ch", "chinese_cht", "en", "japan", "es", "fr", "french", "german", "de",
    "it", "pt", "ru", "korean", "ko", "latin", "spanish", "spa", "es_es", "es-419",
}
_SIGNATURE_KERNEL = None
_DEFAULT_SIG_KERNEL = None

_PADDLE_REC_BY_KIND = {
    "rec": "PP-OCRv5_server_rec",
    "rec_ch_mobile": "PP-OCRv5_mobile_rec",
    "rec_latin": "latin_PP-OCRv5_mobile_rec",
    "rec_en": "en_PP-OCRv5_mobile_rec",
    "rec_eslav": "eslav_PP-OCRv5_mobile_rec",
    "rec_korean": "korean_PP-OCRv5_mobile_rec",
}


class FastCpuOcr:
    """Batched detector + widened lines + accurate batched recognizer and shared cache."""

    PAD_X, PAD_Y = 0.35, 0.12
    PAD_X_WIDE = 0.58
    CACHE_SIZE, CACHE_DIFF = 512, 0.04
    CACHE_DIFF_LATIN = 0.003
    DET_SCALE = 1.0

    def __init__(self, device="cpu", backend=None, onnx_device=None, device_id: int | None = None,
                 intra_threads: int | None = None, det_model_name: str = "PP-OCRv5_mobile_det",
                 det_batch_size: int | None = None, rec_batch_size: int | None = None,
                 lang: str = "ch", models_pref: str = "auto"):
        from collections import OrderedDict
        from qiroocr.extraction import onnx_ocr
        self.lang = onnx_ocr.normalize_lang(lang)
        self.models_pref = models_pref or "auto"
        is_latin = onnx_ocr.rec_model_kind(self.lang, self.models_pref) in ("rec_latin", "rec_en")
        self._is_latin = is_latin
        self.cache_diff = self.CACHE_DIFF_LATIN if is_latin else self.CACHE_DIFF
        if is_latin:
            # Top diacritics, inverted marks (!/?), and descenders need extra vertical margin.
            self.PAD_Y = 0.18
        backend = (backend or os.environ.get("QIRO_OCR_BACKEND") or "auto").lower()
        onnx_setting = (onnx_device or os.environ.get("QIRO_OCR_ONNX_DEVICE") or "auto").lower()
        if str(device).startswith("cpu") and onnx_setting == "auto":
            onnx_setting = "cpu"
        self.backend = "paddle"
        self.device_id = 0
        self.provider = "CPUExecutionProvider"
        self.fallback_reason: str | None = None
        self.det_batch_size = det_batch_size
        self.rec_batch_size = rec_batch_size
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        if backend in ("auto", "onnx") and det_model_name == "PP-OCRv5_mobile_det":
            try:
                if onnx_ocr.available():
                    provider, picked_id, timings = onnx_ocr.pick_provider_ex(onnx_setting)
                    if device_id is not None:
                        picked_id = int(device_id)
                    try:
                        self._init_onnx_pair(
                            onnx_ocr, provider, picked_id,
                            intra_threads, det_batch_size, rec_batch_size, timings,
                        )
                    except Exception as gpu_exc:
                        if provider == "CPUExecutionProvider":
                            raise
                        self.fallback_reason = f"{provider}:{picked_id}: {gpu_exc}"
                        print(
                            f"Fast OCR: ONNX GPU failed ({self.fallback_reason}); "
                            "trying ONNX CPU",
                            file=sys.stderr, flush=True,
                        )
                        self._init_onnx_pair(
                            onnx_ocr, "CPUExecutionProvider", 0,
                            intra_threads, det_batch_size, rec_batch_size, {"fallback": self.fallback_reason},
                        )
            except Exception as exc:
                self.fallback_reason = str(exc)
                try:
                    from qiroocr.extraction import onnx_ocr
                    if onnx_ocr.available() and onnx_setting != "cpu":
                        self._init_onnx_pair(
                            onnx_ocr, "CPUExecutionProvider", 0,
                            intra_threads, det_batch_size, rec_batch_size, {"fallback": self.fallback_reason},
                        )
                except Exception as cpu_exc:
                    self.fallback_reason = f"{exc}; onnx-cpu: {cpu_exc}"
                if self.backend == "paddle":
                    print(
                        f"Fast OCR: ONNX unavailable ({self.fallback_reason}); using PaddleOCR",
                        file=sys.stderr, flush=True,
                    )
        if self.backend == "paddle":
            from paddleocr import TextDetection, TextRecognition
            rec_kind = onnx_ocr.rec_model_kind(self.lang, self.models_pref)
            rec_name = _PADDLE_REC_BY_KIND.get(rec_kind, "PP-OCRv5_server_rec")
            self.det = TextDetection(model_name=det_model_name, device=device, enable_mkldnn=False)
            self.rec = TextRecognition(model_name=rec_name, device=device, enable_mkldnn=False)
            self.det_batch_size = det_batch_size or (16 if not str(device).startswith("cpu") else 4)
            self.rec_batch_size = rec_batch_size or (32 if not str(device).startswith("cpu") else 8)
        self._cache = OrderedDict()
        self._images = []
        self._empty_thumbs = []
        self.hits = self.misses = 0
        self.image_hits = 0

    def _init_onnx_pair(self, onnx_ocr, provider: str, picked_id: int, intra_threads,
                        det_batch_size, rec_batch_size, timings: dict) -> None:
        self.provider = provider
        self.device_id = int(picked_id)
        self.det = onnx_ocr.OnnxDetection(
            provider, device_id=self.device_id, intra_threads=intra_threads,
            batch_size=det_batch_size,
        )
        self.rec = onnx_ocr.OnnxRecognition(
            provider, device_id=self.device_id, intra_threads=intra_threads,
            batch_size=rec_batch_size, lang=self.lang, models_pref=self.models_pref,
        )
        if provider == "CUDAExecutionProvider":
            self.backend = "onnx-cuda"
        elif provider.startswith("Dml"):
            self.backend = "onnx-directml"
        else:
            self.backend = "onnx-cpu"
        print(f"Fast OCR ({self.lang}:{self.rec.model_kind}): {self.backend} (dev={self.device_id}) {timings}", file=sys.stderr, flush=True)

    @staticmethod
    def _signature(crop, height=24):
        """Return a fixed-height signature of white text with a dark outline, ignoring the background."""
        import cv2
        import numpy as np
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        global _SIGNATURE_KERNEL, _DEFAULT_SIG_KERNEL
        if os.environ.get("QIRO_SPEED_KERNELS") == "1":
            if _SIGNATURE_KERNEL is None:
                _SIGNATURE_KERNEL = np.ones((7, 7), np.uint8)
            kernel = _SIGNATURE_KERNEL
        else:
            if _DEFAULT_SIG_KERNEL is None:
                _DEFAULT_SIG_KERNEL = np.ones((7, 7), np.uint8)
            kernel = _DEFAULT_SIG_KERNEL
        eroded = cv2.erode(grey, kernel)
        _, dark = cv2.threshold(eroded, 69, 255, cv2.THRESH_BINARY_INV)
        outline = cv2.dilate(dark, kernel)
        _, lit = cv2.threshold(grey, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(lit, outline)
        h, w = mask.shape
        scale = height / max(1, h)
        small = cv2.resize(mask, (max(8, int(round(w * scale))), height),
                           interpolation=cv2.INTER_AREA)
        return small > 96

    def _same(self, a, b, min_union=40, a_sum: int | None = None, b_sum: int | None = None):
        import numpy as np
        if a.shape != b.shape:
            return False
        sa = int(np.count_nonzero(a)) if a_sum is None else a_sum
        sb = int(np.count_nonzero(b)) if b_sum is None else b_sum
        if sa + sb < min_union:
            return False
        diff_thr = getattr(self, "cache_diff", self.CACHE_DIFF)
        smax = sa if sa >= sb else sb
        if abs(sa - sb) > diff_thr * smax + 1e-9:
            return False
        inter = int(np.count_nonzero(a & b))
        union = sa + sb - inter
        return union >= min_union and (sa + sb - 2 * inter) / union <= diff_thr

    def _lookup_unlocked(self, sig, sig_sum: int | None = None):
        for key, entry in reversed(self._cache.items()):
            cached, text, score = entry[0], entry[1], entry[2]
            c_sum = entry[3] if len(entry) > 3 else None
            if abs(cached.shape[1] - sig.shape[1]) > 1:
                continue
            width = min(cached.shape[1], sig.shape[1])
            w_same = (width == cached.shape[1] == sig.shape[1])
            if self._same(
                cached[:, :width], sig[:, :width],
                a_sum=c_sum if w_same else None,
                b_sum=sig_sum if w_same else None,
            ):
                self._cache.move_to_end(key)
                return text, score
        return None

    def _rec_batch(self, crops):
        with self._infer_lock:
            if self.backend == "paddle":
                bs = max(1, int(self.rec_batch_size or 32))
                return list(self.rec.predict(crops, batch_size=min(bs, len(crops))))
            return list(self.rec.predict(crops))

    def _det_batch(self, images, limit_side: int | None = None, box_thresh: float | None = None):
        with self._infer_lock:
            if self.backend == "paddle":
                bs = max(1, int(self.det_batch_size or 16))
                return list(self.det.predict(images, batch_size=min(bs, len(images))))
            kwargs = {}
            if limit_side is not None:
                kwargs["limit_side"] = limit_side
            if box_thresh is not None:
                kwargs["box_thresh"] = box_thresh
            try:
                return list(self.det.predict(images, **kwargs))
            except TypeError:
                return list(self.det.predict(images))

    def _read(self, crops):
        """Batched reading across multiple images with cache and intra-batch deduplication."""
        if not crops:
            return []
        import numpy as np
        sig_h = 36 if getattr(self, "_is_latin", False) else 24
        sigs = [self._signature(c, height=sig_h) for c in crops]
        sig_sums = [int(np.count_nonzero(s)) for s in sigs]
        out: list[tuple[str, float] | None] = [None] * len(crops)
        unique_crops: list = []
        unique_sigs: list = []
        unique_sums: list[int] = []
        unique_groups: list[list[int]] = []

        with self._lock:
            for i, (sig, s_sum) in enumerate(zip(sigs, sig_sums)):
                hit = self._lookup_unlocked(sig, sig_sum=s_sum)
                if hit is not None:
                    out[i] = hit
                    continue
                # Deduplicate within the same batch: if 8 frames carry the same phrase, read once.
                matched_group = None
                for g_idx, (g_sig, g_sum) in enumerate(zip(unique_sigs, unique_sums)):
                    if abs(g_sig.shape[1] - sig.shape[1]) <= 1:
                        w = min(g_sig.shape[1], sig.shape[1])
                        w_same = (w == g_sig.shape[1] == sig.shape[1])
                        if self._same(
                            g_sig[:, :w], sig[:, :w],
                            a_sum=g_sum if w_same else None,
                            b_sum=s_sum if w_same else None,
                        ):
                            matched_group = g_idx
                            break
                if matched_group is not None:
                    unique_groups[matched_group].append(i)
                else:
                    unique_sigs.append(sig)
                    unique_sums.append(s_sum)
                    unique_crops.append(crops[i])
                    unique_groups.append([i])
            self.hits += len(crops) - len(unique_crops)
            self.misses += len(unique_crops)

        if unique_crops:
            preds = self._rec_batch(unique_crops)
            with self._lock:
                for g_sig, g_sum, indices, res in zip(unique_sigs, unique_sums, unique_groups, preds):
                    val = (str(res["rec_text"]), float(res["rec_score"]))
                    for idx in indices:
                        out[idx] = val
                    if val[1] >= 0.85:
                        self._cache[id(g_sig), len(self._cache)] = (g_sig, val[0], val[1], g_sum)
                        while len(self._cache) > self.CACHE_SIZE:
                            self._cache.popitem(last=False)
        return out

    def _lines(self, polys, width, height, image=None):
        import numpy as np
        raw = []
        for p in polys:
            p = np.asarray(p, dtype=float)
            raw.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
        raw.sort(key=lambda b: b[0])
        lines = []
        for b in raw:
            bh = max(1.0, b[3] - b[1])
            bw = max(1.0, b[2] - b[0])
            merged = False
            for line in lines:
                lh = max(1.0, line[3] - line[1])
                lw = max(1.0, line[2] - line[0])
                max_h = max(lh, bh)
                overlap_y = min(line[3], b[3]) - max(line[1], b[1])
                overlap_x = min(line[2], b[2]) - max(line[0], b[0])
                cy_diff = abs(((line[1] + line[3]) * 0.5) - ((b[1] + b[3]) * 0.5))
                # Horizontal NMS: suppress or merge overlapping sub-boxes of the same phrase.
                if overlap_y > 0.45 * min(lh, bh) and overlap_x > 0.50 * min(lw, bw):
                    if overlap_x >= 0.75 * min(lw, bw) and min(lh, bh) < 0.70 * max_h:
                        # Discard the smaller sub-box if already contained inside a larger box.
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
                    overlap_y >= 0.70 * min(lh, bh)
                    and overlap_x >= 0.15 * min(lw, bw)
                    and min(lh, bh) >= 0.45 * max_h
                    and cy_diff <= 0.25 * max_h
                ):
                    line[:] = [min(line[0], b[0]), min(line[1], b[1]), max(line[2], b[2]), max(line[3], b[3])]
                    merged = True
                    break
                gap_x = b[0] - line[2]
                if (
                    overlap_y > 0.5 * min(lh, bh)
                    and gap_x <= 1.5 * max_h
                    and min(lh, bh) >= 0.65 * max_h
                    and cy_diff <= 0.22 * max_h
                ):
                    line[:] = [min(line[0], b[0]), min(line[1], b[1]), max(line[2], b[2]), max(line[3], b[3])]
                    merged = True
                    break
            if not merged:
                lines.append(list(b))
        gray = None
        if image is not None and lines:
            gray = image.max(axis=2) if image.ndim == 3 else image
        pad_wide = getattr(self, "PAD_X_WIDE", max(self.PAD_X, 0.58))
        boxes = []
        for idx, (x0, y0, x1, y1) in enumerate(lines):
            h = y1 - y0
            left = max(0, int(x0 - self.PAD_X * h))
            right = min(width, int(round(x1 + self.PAD_X * h)))
            w_left = max(0, int(x0 - pad_wide * h))
            w_right = min(width, int(round(x1 + pad_wide * h)))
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
            top = max(0, int(y0 - self.PAD_Y * h))
            bottom = min(height, int(round(y1 + self.PAD_Y * h)))
            if gray is not None and bottom > top:
                pad_v = max(2, (bottom - top) // 10)
                y_a = top + pad_v
                y_b = max(y_a + 1, bottom - pad_v)
                core = gray[y_a:y_b, left:max(left + 1, right)]
                thr = max(180.0, float(np.percentile(core, 95)) * 0.78) if core.size else 255.0
                if w_left < left:
                    lw = gray[y_a:y_b, w_left:left]
                    if lw.size and 0.025 <= float((lw >= thr).mean()) <= 0.45:
                        left = w_left
                if w_right > right:
                    rw = gray[y_a:y_b, right:w_right]
                    if rw.size and 0.025 <= float((rw >= thr).mean()) <= 0.45:
                        right = w_right
            boxes.append((left, top, max(left + 1, right), bottom))
        return sorted(boxes, key=lambda b: (b[1], b[0]))

    def _detect(self, images):
        import cv2
        import numpy as np
        if self.DET_SCALE == 1:
            return self._det_batch(images)
        small = [cv2.resize(im, None, fx=self.DET_SCALE, fy=self.DET_SCALE, interpolation=cv2.INTER_AREA)
                 for im in images]
        return [{"dt_polys": [np.asarray(poly, dtype=float) / self.DET_SCALE for poly in found["dt_polys"]]}
                for found in self._det_batch(small)]

    def predict(self, images):
        if not isinstance(images, list):
            images = [images]
        if not images:
            return []
        import numpy as np
        sigs = [self._signature(image, 48) for image in images]
        sig_sums = [int(np.count_nonzero(s)) for s in sigs]
        import cv2
        thumbs = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im, (64, 16), interpolation=cv2.INTER_AREA) for im in images]
        results: list[dict | None] = [None] * len(images)
        todo: list[int] = []
        todo_sigs: list = []
        todo_sums: list[int] = []
        todo_groups: list[list[int]] = []
        empty_res = {"rec_polys": [], "rec_texts": [], "rec_scores": []}
        with self._lock:
            for i, (sig, s_sum, th) in enumerate(zip(sigs, sig_sums, thumbs)):
                hit = None
                for entry in reversed(self._images):
                    sig0, res0 = entry[0], entry[1]
                    s0 = entry[2] if len(entry) > 2 else None
                    if self._same(sig0, sig, 120, a_sum=s0, b_sum=s_sum):
                        hit = res0
                        break
                if hit is not None:
                    results[i] = hit
                    continue
                if s_sum < 40:
                    empty_hit = False
                    for eth in reversed(self._empty_thumbs):
                        diff = np.abs(eth.astype(np.int16) - th.astype(np.int16))
                        if int(diff.max()) <= 6 and float(diff.mean()) <= 1.2:
                            empty_hit = True
                            break
                    if empty_hit:
                        results[i] = empty_res
                        continue
                matched = None
                for g_idx, (g_sig, g_sum) in enumerate(zip(todo_sigs, todo_sums)):
                    if self._same(g_sig, sig, 120, a_sum=g_sum, b_sum=s_sum):
                        matched = g_idx
                        break
                if matched is not None:
                    todo_groups[matched].append(i)
                else:
                    todo_sigs.append(sig)
                    todo_sums.append(s_sum)
                    todo.append(i)
                    todo_groups.append([i])
            self.image_hits += len(images) - len(todo)

        if not todo:
            return results

        found_list = self._detect([images[i] for i in todo])
        per_image_boxes: list[tuple[int, list[int], list]] = []
        all_line_crops: list = []
        line_counts: list[int] = []
        for idx, grp, found in zip(todo, todo_groups, found_list):
            image = images[idx]
            height, width = image.shape[:2]
            boxes = [b for b in self._lines(found["dt_polys"], width, height, image=image) if b[2] > b[0] and b[3] > b[1]]
            per_image_boxes.append((idx, grp, boxes))
            line_counts.append(len(boxes))
            for b in boxes:
                all_line_crops.append(image[b[1]:b[3], b[0]:b[2]])

        all_readings = self._read(all_line_crops) if all_line_crops else []
        cursor = 0
        new_cache_entries = []
        new_empty_thumbs = []
        for (idx, grp, boxes), count in zip(per_image_boxes, line_counts):
            texts, scores = [], []
            if count:
                for text, score in all_readings[cursor:cursor + count]:
                    texts.append(text)
                    scores.append(score)
                cursor += count
            polys = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in boxes]
            result = {"rec_polys": polys, "rec_texts": texts, "rec_scores": scores}
            for g_i in grp:
                results[g_i] = result
            if texts and (not scores or min(scores) >= 0.85):
                new_cache_entries.append((sigs[idx], result, sig_sums[idx]))
            elif not texts and sig_sums[idx] < 40:
                new_empty_thumbs.append(thumbs[idx])

        if new_cache_entries or new_empty_thumbs:
            with self._lock:
                if new_cache_entries:
                    self._images.extend(new_cache_entries)
                    del self._images[:-64]
                if new_empty_thumbs:
                    self._empty_thumbs.extend(new_empty_thumbs)
                    del self._empty_thumbs[:-32]
        return results

    def predict_known(self, images, boxes_per_image):
        """Direct recognition on known boxes without re-running OnnxDetection (uses _images cache)."""
        if not images:
            return []
        import numpy as np
        sigs = [self._signature(im, 48) for im in images]
        sig_sums = [int(np.count_nonzero(s)) for s in sigs]
        results = [None] * len(images)
        todo = []
        todo_groups = []
        todo_sigs = []
        todo_sums = []
        with self._lock:
            for i, (sig, s_sum) in enumerate(zip(sigs, sig_sums)):
                hit = None
                for entry in reversed(self._images):
                    sig0, res0 = entry[0], entry[1]
                    s0 = entry[2] if len(entry) > 2 else None
                    if self._same(sig0, sig, 120, a_sum=s0, b_sum=s_sum):
                        hit = res0
                        break
                if hit is not None:
                    results[i] = hit
                    continue
                matched = None
                for g_idx, (g_sig, g_sum) in enumerate(zip(todo_sigs, todo_sums)):
                    if self._same(g_sig, sig, 120, a_sum=g_sum, b_sum=s_sum):
                        matched = g_idx
                        break
                if matched is not None:
                    todo_groups[matched].append(i)
                else:
                    todo_sigs.append(sig)
                    todo_sums.append(s_sum)
                    todo.append(i)
                    todo_groups.append([i])
            self.image_hits += len(images) - len(todo)

        if not todo:
            return results

        per_crops = []
        counts = []
        valid_boxes = []
        for idx in todo:
            im = images[idx]
            boxes = boxes_per_image[idx]
            h, w = im.shape[:2]
            clamped = []
            for x0, y0, x1, y1 in boxes:
                cx0, cy0 = max(0, int(x0)), max(0, int(y0))
                cx1, cy1 = min(w, int(x1)), min(h, int(y1))
                if cx1 > cx0 and cy1 > cy0:
                    clamped.append((cx0, cy0, cx1, cy1))
                    per_crops.append(im[cy0:cy1, cx0:cx1])
            counts.append(len(clamped))
            valid_boxes.append(clamped)
        readings = self._read(per_crops) if per_crops else []
        cur = 0
        new_cache_entries = []
        for idx, grp, boxes, cnt in zip(todo, todo_groups, valid_boxes, counts):
            texts, scores = [], []
            if cnt:
                for text, score in readings[cur:cur + cnt]:
                    texts.append(text)
                    scores.append(score)
                cur += cnt
            polys = [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b in boxes]
            result = {"rec_polys": polys, "rec_texts": texts, "rec_scores": scores}
            for g_i in grp:
                results[g_i] = result
            if texts and (not scores or min(scores) >= 0.85):
                new_cache_entries.append((sigs[idx], result, sig_sums[idx]))
        if new_cache_entries:
            with self._lock:
                self._images.extend(new_cache_entries)
                del self._images[:-64]
        return results

    def predict_signs(self, images, limit_side: int | None = None, box_thresh: float | None = None) -> list[list]:
        """Detect and read signs in batches (including 90 CCW rotation for vertical text)."""
        import cv2

        if not isinstance(images, list):
            images = [images]
        if not images:
            return []

        found_list = self._det_batch(images, limit_side=limit_side, box_thresh=box_thresh)
        all_crops: list = []
        # Each entry: (img_idx, box_poly, raw_crop_idx | None, ccw_crop_idx | None)
        plan: list[tuple[int, list, int | None, int | None]] = []

        for img_idx, (image, found) in enumerate(zip(images, found_list)):
            h, w = image.shape[:2]
            polys = found.get("dt_polys", []) if isinstance(found, dict) else []
            for poly in polys:
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                x0 = max(0, int(min(xs)))
                x1 = min(w, int(round(max(xs))))
                y0 = max(0, int(min(ys)))
                y1 = min(h, int(round(max(ys))))
                bw, bh = x1 - x0, y1 - y0
                if bw < 6 or bh < 6:
                    continue
                box_poly = [[float(x0), float(y0)], [float(x1), float(y0)],
                            [float(x1), float(y1)], [float(x0), float(y1)]]
                if bh > bw * 1.25:
                    py = max(2, int(0.45 * bw))
                    px = max(2, int(0.15 * bw))
                    crop = image[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
                    if crop.size == 0:
                        continue
                    ccw = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    if bh > bw * 1.70:
                        ccw_idx = len(all_crops)
                        all_crops.append(ccw)
                        plan.append((img_idx, box_poly, None, ccw_idx))
                    else:
                        raw_idx = len(all_crops)
                        all_crops.append(crop)
                        ccw_idx = len(all_crops)
                        all_crops.append(ccw)
                        plan.append((img_idx, box_poly, raw_idx, ccw_idx))
                else:
                    px = max(2, int(0.35 * bh))
                    py = max(2, int(0.12 * bh))
                    crop = image[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
                    if crop.size == 0:
                        continue
                    raw_idx = len(all_crops)
                    all_crops.append(crop)
                    plan.append((img_idx, box_poly, raw_idx, None))

        preds = self._rec_batch(all_crops) if all_crops else []
        per_image: list[list] = [[] for _ in images]
        for img_idx, box_poly, raw_idx, ccw_idx in plan:
            best_text, best_score = "", 0.0
            if raw_idx is not None and ccw_idx is not None:
                r_raw = preds[raw_idx]
                r_ccw = preds[ccw_idx]
                s_raw = float(r_raw.get("rec_score", 0.0))
                s_ccw = float(r_ccw.get("rec_score", 0.0))
                best = r_ccw if s_ccw >= s_raw else r_raw
                best_text = str(best.get("rec_text", ""))
                best_score = float(best.get("rec_score", 0.0))
            elif ccw_idx is not None:
                r = preds[ccw_idx]
                best_text = str(r.get("rec_text", ""))
                best_score = float(r.get("rec_score", 0.0))
            elif raw_idx is not None:
                r = preds[raw_idx]
                best_text = str(r.get("rec_text", ""))
                best_score = float(r.get("rec_score", 0.0))
            per_image[img_idx].append([box_poly, (best_text, best_score)])
        return per_image

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._images.clear()
            self.det = None
            self.rec = None
        gc.collect()


def resolve_models(setting, device, lang):
    """``auto``: mobile on CPU and fast/ONNX on supported languages; ``server`` · ``mobile``."""
    from qiroocr.extraction import onnx_ocr
    setting = (setting or "auto").lower()
    norm = onnx_ocr.normalize_lang(lang)
    if norm not in MOBILE_LANGS and not onnx_ocr.supports_lang(norm):
        return "server"
    if setting == "auto":
        return "mobile" if device == "cpu" else "server"
    return "mobile" if setting == "mobile" else "server"


def build_ocr(lang="ch", use_gpu=False, det_model_dir=None, rec_model_dir=None):
    from paddleocr import PaddleOCR
    from qiroocr.extraction import onnx_ocr
    norm_lang = onnx_ocr.normalize_lang(lang)
    device = diagnose(use_gpu)["device"]
    if int(version("paddleocr").split(".")[0]) >= 3:
        use_ori = os.environ.get("QIRO_TEXTLINE_ORIENTATION", "0") == "1"
        rec_batch = max(1, int(os.environ.get("QIRO_REC_BATCH", "32")))
        models_pref = os.environ.get("QIRO_OCR_MODELS", "auto")
        backend_pref = os.environ.get("QIRO_OCR_BACKEND", "auto")
        if not det_model_dir and not rec_model_dir and not use_ori and (norm_lang in MOBILE_LANGS or onnx_ocr.supports_lang(norm_lang)):
            resolved = resolve_models(models_pref, device, norm_lang)
            if resolved == "mobile" or (models_pref.lower() == "auto" and backend_pref.lower() in ("auto", "onnx")):
                return FastCpuOcr(device, lang=norm_lang, models_pref=models_pref)
            if resolved == "server":
                return FastCpuOcr(device, backend="paddle", det_model_name="PP-OCRv5_server_det", lang=norm_lang, models_pref=models_pref)
        options = dict(lang=lang, device=device, enable_mkldnn=False, use_doc_orientation_classify=False,
                       use_doc_unwarping=False, use_textline_orientation=use_ori,
                       text_det_limit_side_len=1920, text_det_limit_type="max", text_recognition_batch_size=rec_batch)
        if det_model_dir:
            options["text_detection_model_dir"] = det_model_dir
        if rec_model_dir:
            options["text_recognition_model_dir"] = rec_model_dir
        return PaddleOCR(**options)
    return PaddleOCR(lang=lang, use_gpu=device != "cpu", det_model_dir=det_model_dir, rec_model_dir=rec_model_dir)


def _write(stream, payload):
    data = pickle.dumps(payload, protocol=5)
    stream.write(struct.pack("<Q", len(data)))
    stream.write(data)
    stream.flush()


def _read(stream):
    header = stream.read(8)
    if len(header) != 8:
        raise EOFError("Paddle worker terminated")
    size = struct.unpack("<Q", header)[0]
    if size > 256 * 1024 * 1024:
        raise ValueError("Paddle message too large")
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            raise EOFError("Incomplete Paddle response")
        chunks.append(chunk)
        size -= len(chunk)
    return pickle.loads(b"".join(chunks))


def _worker(mode):
    output, input_stream = sys.stdout.buffer, sys.stdin.buffer
    engines = {}
    with contextlib.redirect_stdout(sys.stderr):
        try:
            _write(output, {"ok": diagnose(mode)})
            while True:
                request = _read(input_stream)
                if request["op"] == "close":
                    return
                lang = request.get("lang", "ch")
                if lang not in engines:
                    engines[lang] = build_ocr(lang, mode)
                engine = engines[lang]
                if request["op"] == "load":
                    result = True
                elif hasattr(engine, "predict"):
                    result = normalize_output(list(engine.predict(request["images"])))
                else:
                    result = [normalize_output(engine.ocr(image))[0] for image in request["images"]]
                _write(output, {"ok": result})
        except BaseException as exc:
            _write(output, {"error": f"{type(exc).__name__}: {exc}"})


class _EngineProxy:
    def __init__(self, pool, lang):
        self.pool, self.lang = pool, lang

    def ocr(self, crop):
        return self.pool.batch(self.lang, [crop])


class OcrPool:
    def __init__(self, use_gpu=False, timeout=240, is_cancelled=None, models="auto",
                 intra_threads: int | None = None, in_process: bool | None = None):
        self.mode = ("gpu" if use_gpu else "cpu") if isinstance(use_gpu, bool) else use_gpu
        self.models = models or "auto"
        self.backend = "auto"
        self.onnx_device = "auto"
        self.intra_threads = intra_threads
        self.in_process = in_process
        self.timeout, self.is_cancelled = timeout, is_cancelled
        self.process, self.status, self._engines = None, {}, {}
        self._local_engines: dict[str, FastCpuOcr] = {}
        self._local_lock = threading.Lock()
        self._responses = queue.Queue()
        self._log = None
        self.reuse_cache = None
        self.reuse_kernels = False
        self._kernel_prev_env: str | None = None

    def _should_use_in_process(self, lang: str) -> bool:
        from qiroocr.extraction import onnx_ocr
        norm_lang = onnx_ocr.normalize_lang(lang)
        if self.in_process is False or (norm_lang not in MOBILE_LANGS and not onnx_ocr.supports_lang(norm_lang)):
            return False
        models = (self.models or os.environ.get("QIRO_OCR_MODELS") or "auto").lower()
        backend = (self.backend or os.environ.get("QIRO_OCR_BACKEND") or "auto").lower()
        if backend == "paddle":
            return False
        if models == "server" and norm_lang in onnx_ocr.CH_LANGS:
            return False
        if backend not in ("auto", "onnx"):
            return False
        try:
            return onnx_ocr.available()
        except Exception:
            return False

    def _ensure_local(self, lang: str) -> FastCpuOcr:
        from qiroocr.extraction import onnx_ocr
        norm_lang = onnx_ocr.normalize_lang(lang)
        with self._local_lock:
            if norm_lang in self._local_engines:
                return self._local_engines[norm_lang]
            if self.reuse_kernels:
                os.environ["QIRO_SPEED_KERNELS"] = "1"
            onnx_dev = (self.onnx_device or os.environ.get("QIRO_OCR_ONNX_DEVICE") or "auto").lower()
            if self.mode == "cpu" and onnx_dev == "auto":
                onnx_dev = "cpu"
            engine = FastCpuOcr(
                device="cpu" if self.mode == "cpu" else "gpu",
                backend="onnx",
                onnx_device=onnx_dev,
                intra_threads=self.intra_threads,
                lang=norm_lang,
                models_pref=getattr(self, "models", "auto"),
            )
            if self.mode == "gpu" and engine.backend == "onnx-cpu" and onnx_dev == "auto":
                # If the user explicitly requested GPU and neither DirectML nor CUDA ONNX is available, fail cleanly.
                from qiroocr.extraction import onnx_ocr
                import onnxruntime as ort
                avail = ort.get_available_providers()
                if "DmlExecutionProvider" not in avail and "CUDAExecutionProvider" not in avail:
                    engine.close()
                    raise RuntimeError("GPU requested but neither DirectML nor CUDA is available.")
            if not self.status:
                if engine.backend == "onnx-cpu":
                    dev_str = "cpu"
                    name_str = "CPU (ONNX Runtime)"
                elif engine.backend == "onnx-cuda":
                    dev_str = f"gpu:cuda:{engine.device_id}"
                    name_str = "CUDA (ONNX Runtime)"
                elif engine.backend == "onnx-directml":
                    dev_str = f"gpu:dml:{engine.device_id}"
                    name_str = f"DirectML GPU #{engine.device_id} (ONNX)"
                else:
                    dev_str = "cpu" if self.mode == "cpu" else "gpu"
                    name_str = "PaddleOCR (CPU)" if self.mode == "cpu" else "PaddleOCR (GPU)"
                self.status = {"device": dev_str, "name": name_str, "backend": engine.backend}
            self._local_engines[norm_lang] = engine
            return engine

    def _start(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        (root / "reports").mkdir(exist_ok=True)
        log_path = root / "reports" / "paddle-worker.log"
        if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
            log_path.write_bytes(b"")
        self._log = log_path.open("ab")
        executable = sys.executable.replace("pythonw.exe", "python.exe")
        env = os.environ.copy()
        env["PADDLE_PDX_CACHE_HOME"] = str(root / ".cache/paddlex")
        env["HF_HOME"] = str(root / ".cache/huggingface")
        env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONUTF8"] = "1"
        env["QIRO_OCR_MODELS"] = self.models
        if self.reuse_kernels:
            env["QIRO_SPEED_KERNELS"] = "1"
        else:
            env.pop("QIRO_SPEED_KERNELS", None)
        env["QIRO_OCR_BACKEND"] = getattr(self, "backend", "auto") or "auto"
        env["QIRO_OCR_ONNX_DEVICE"] = getattr(self, "onnx_device", "auto") or "auto"
        env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        self.process = subprocess.Popen(
            [executable, "-m", "qiroocr.extraction.paddle_worker_main", "--worker", self.mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        process, responses = self.process, self._responses

        def receive():
            try:
                while True:
                    responses.put(_read(process.stdout))
            except Exception as exc:
                responses.put({"error": str(exc)})

        self._reader = threading.Thread(target=receive, daemon=True)
        self._reader.start()
        try:
            self.status = self._response()
        except BaseException:
            self.close()
            raise

    def _response(self):
        import time
        until = time.monotonic() + self.timeout
        while time.monotonic() < until:
            if self.is_cancelled and self.is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                try:
                    self.close()
                finally:
                    raise ExtractionCancelled()
            try:
                response = self._responses.get(timeout=.1)
            except queue.Empty:
                continue
            if "error" in response:
                self.close()
                raise RuntimeError(response["error"])
            return response["ok"]
        self.close()
        raise TimeoutError("Paddle timed out; check reports/paddle-worker.log")

    def get(self, lang):
        from qiroocr.extraction import onnx_ocr
        lang = onnx_ocr.normalize_lang(lang or "ch")
        if self.is_cancelled and self.is_cancelled():
            from qiroocr.extraction.pipeline import ExtractionCancelled
            raise ExtractionCancelled()
        if self._should_use_in_process(lang):
            self._ensure_local(lang)
            if lang not in self._engines:
                self._engines[lang] = _EngineProxy(self, lang)
            return self._engines[lang]
        if self.process is None:
            self._start()
        if lang not in self._engines:
            _write(self.process.stdin, {"op": "load", "lang": lang})
            self._response()
            self._engines[lang] = _EngineProxy(self, lang)
        return self._engines[lang]

    def batch(self, lang, images):
        if not images:
            return []
        if self.reuse_cache is not None:
            import numpy as np
            keys = [
                (lang, str(im.dtype), tuple(im.shape),
                 hashlib.blake2b(memoryview(np.ascontiguousarray(im)), digest_size=16).digest())
                for im in images
            ]
            with self._local_lock:
                cached = [self.reuse_cache.get(key) for key in keys]
            missing = [i for i, val in enumerate(cached) if val is None]
            if missing:
                results = self._batch_uncached(lang, [images[i] for i in missing])
                missing_map = dict(zip(missing, results))
                with self._local_lock:
                    for i, result in zip(missing, results):
                        if len(self.reuse_cache) < 32768:
                            self.reuse_cache[keys[i]] = result
                return [cached[i] if cached[i] is not None else missing_map[i] for i in range(len(keys))]
            return cached
        return self._batch_uncached(lang, images)

    def _batch_uncached(self, lang, images):
        from qiroocr.extraction import onnx_ocr
        norm_lang = onnx_ocr.normalize_lang(lang or "ch")
        self.get(norm_lang)
        if norm_lang in self._local_engines:
            engine = self._local_engines[norm_lang]
            return normalize_output(list(engine.predict(images)))
        _write(self.process.stdin, {"op": "ocr", "lang": norm_lang, "images": images})
        return self._response()

    def batch_known(self, lang, images, boxes_per_image):
        if not images:
            return []
        from qiroocr.extraction import onnx_ocr
        norm_lang = onnx_ocr.normalize_lang(lang or "ch")
        self.get(norm_lang)
        if norm_lang in self._local_engines:
            engine = self._local_engines[norm_lang]
            if hasattr(engine, "predict_known"):
                return normalize_output(list(engine.predict_known(images, boxes_per_image)))
        return self.batch(norm_lang, images)

    def batch_signs(self, lang, images, limit_side: int | None = None, box_thresh: float | None = None):
        """Batched inference specialized for signs (vertical + horizontal)."""
        if not images:
            return []
        from qiroocr.extraction import onnx_ocr
        norm_lang = onnx_ocr.normalize_lang(lang or "ch")
        self.get(norm_lang)
        if norm_lang in self._local_engines:
            engine = self._local_engines[norm_lang]
            if hasattr(engine, "predict_signs"):
                return engine.predict_signs(images, limit_side=limit_side, box_thresh=box_thresh)
        return self.batch(norm_lang, images)

    def languages(self):
        return list(self._engines)

    def close(self):
        with self._local_lock:
            for eng in self._local_engines.values():
                with contextlib.suppress(Exception):
                    eng.close()
            self._local_engines.clear()
        if self.process:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                if stream:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()
        reader = getattr(self, "_reader", None)
        if reader and reader is not threading.current_thread():
            reader.join(timeout=2)
        if self._log:
            self._log.close()
        self.process, self._log = None, None
        self._engines.clear()
        self._responses = queue.Queue()
        gc.collect()


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker(sys.argv[-1])
