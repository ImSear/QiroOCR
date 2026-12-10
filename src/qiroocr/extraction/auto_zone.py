"""Fast CPU-first automatic dialogue subtitle zone detector.

Samples keyframes across the episode (~1-3 s on CPU), rejects corner watermarks and
static channel logos, clusters the primary centered dialogue band, and returns a
padded ``Zone`` ready for OCR.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import numpy as np

from qiroocr.models import StyleSpec, Zone


@dataclass
class _CandBox:
    frame_idx: int
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def _sample_keyframes(
    video_path: str | Path,
    sample_count: int = 22,
    is_cancelled: Callable[[], bool] | None = None,
    progress: Callable[[str, int, int, str], None] | None = None,
) -> tuple[list[np.ndarray], int, int]:
    """Sample representative BGR frames across the middle 8%..90% of the video."""
    import av

    def check_cancel() -> None:
        if is_cancelled is not None and is_cancelled():
            raise InterruptedError("Auto-detect cancelled")

    frames: list[np.ndarray] = []
    seen_pts: set[int] = set()
    width = height = 0

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        cc = stream.codec_context
        width = int(cc.width or 0)
        height = int(cc.height or 0)
        tb = float(stream.time_base or 0) or (1.0 / 1000.0)
        dur_sec = 0.0
        if container.duration:
            dur_sec = float(container.duration) / float(av.time_base)
        elif stream.duration:
            dur_sec = float(stream.duration) * tb

        count = max(4, int(sample_count))
        if dur_sec > 1.5:
            targets = [
                dur_sec * (0.08 + 0.82 * (i / max(1, count - 1)))
                for i in range(count)
            ]
            for idx, sec in enumerate(targets):
                check_cancel()
                if progress is not None:
                    progress("Auto-detecting zones", idx + 1, count, "")
                pts_target = int(round(sec / tb))
                try:
                    container.seek(pts_target, stream=stream, backward=True)
                    for frame in container.decode(stream):
                        check_cancel()
                        pts = int(frame.pts) if frame.pts is not None else len(frames)
                        if pts not in seen_pts:
                            seen_pts.add(pts)
                            arr = frame.to_ndarray(format="bgr24")
                            if width <= 0 or height <= 0:
                                height, width = arr.shape[:2]
                            frames.append(arr)
                        break
                except InterruptedError:
                    raise
                except Exception:
                    continue

        if len(frames) < min(6, count):
            # Fallback for short clips or streams without usable duration/seek index.
            check_cancel()
            try:
                container.seek(0)
            except Exception:
                pass
            decoded: list[np.ndarray] = []
            try:
                for frame in container.decode(stream):
                    check_cancel()
                    pts = int(frame.pts) if frame.pts is not None else len(decoded)
                    if pts in seen_pts and len(frames) >= 4:
                        continue
                    decoded.append(frame.to_ndarray(format="bgr24"))
                    if width <= 0 or height <= 0:
                        height, width = decoded[-1].shape[:2]
                    if len(decoded) >= count * 6:
                        break
            except InterruptedError:
                raise
            except Exception:
                pass
            if decoded:
                if len(decoded) <= count:
                    frames = decoded
                else:
                    picks = np.linspace(
                        0, len(decoded) - 1, num=count, dtype=int
                    ).tolist()
                    frames = [decoded[i] for i in picks]

    return frames, width, height


def _detect_boxes_cv(frames: list[np.ndarray], limit_side: int = 640) -> list[list[list[list[float]]]]:
    """Lightweight OpenCV bright-stroke dialogue detector fallback when ONNX is unavailable."""
    import cv2

    results: list[list[list[list[float]]]] = []
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 3))
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 7))

    for img in frames:
        h, w = img.shape[:2]
        scale = min(1.0, float(limit_side) / float(max(h, w, 1)))
        rw = max(64, int(round(w * scale)))
        rh = max(32, int(round(h * scale)))
        small = (
            cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
            if (rw != w or rh != h)
            else img
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
        bright = ((gray >= 175) & (tophat >= 28)).astype(np.uint8) * 255
        grad_y = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3))
        edges = (grad_y >= 55).astype(np.uint8) * 255
        combined = cv2.bitwise_and(
            cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))),
            cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))),
        )
        merged = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, horiz_kernel)
        contours, _ = cv2.findContours(
            merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        sx = float(w) / float(rw)
        sy = float(h) / float(rh)
        polys: list[list[list[float]]] = []
        for cnt in contours:
            rx, ry, bw, bh = cv2.boundingRect(cnt)
            if bh < 6 or bh > max(44, int(0.14 * rh)) or bw < max(16, int(0.025 * rw)):
                continue
            if float(bw) / float(max(1, bh)) < 1.1:
                continue
            x0, y0 = rx * sx, ry * sy
            x1, y1 = (rx + bw) * sx, (ry + bh) * sy
            polys.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        results.append(polys)
    return results


def _detect_boxes(
    frames: list[np.ndarray],
    *,
    device: str = "auto",
    limit_side: int = 640,
) -> list[list[list[list[float]]]]:
    if not frames:
        return []
    dev = str(device or "auto").strip().lower()
    provider = "CPUExecutionProvider"
    if dev in ("gpu", "cuda"):
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                provider = "CUDAExecutionProvider"
            elif "DmlExecutionProvider" in avail:
                provider = "DmlExecutionProvider"
        except Exception:
            provider = "CPUExecutionProvider"

    try:
        from qiroocr.extraction import onnx_ocr
        from qiroocr.extraction.onnx_ocr import OnnxDetection

        det_name = onnx_ocr.MODELS["det"][0]
        if (onnx_ocr.MODEL_DIR / det_name).is_file():
            det = OnnxDetection(
                provider=provider,
                limit_side=limit_side,
                box_thresh=0.50,
                batch_size=min(24, max(1, len(frames))),
            )
            preds = det.predict(frames, batch_size=min(24, len(frames)), limit_side=limit_side)
            return [list(item.get("dt_polys") or []) for item in preds]
    except Exception:
        pass
    return _detect_boxes_cv(frames, limit_side=limit_side)


def _filter_candidates(
    polys_per_frame: list[list[list[list[float]]]],
    w: int,
    h: int,
) -> list[_CandBox]:
    min_h = max(8.0, 0.014 * h)
    max_h = max(32.0, 0.22 * h)
    min_w = max(12.0, 0.018 * w)
    n_frames = max(1, len(polys_per_frame))

    raw: list[_CandBox] = []
    for f_idx, polys in enumerate(polys_per_frame):
        for poly in polys:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            if not xs or not ys:
                continue
            x0, x1 = max(0.0, min(xs)), min(float(w), max(xs))
            y0, y1 = max(0.0, min(ys)), min(float(h), max(ys))
            bw, bh = x1 - x0, y1 - y0
            if bw < min_w or bh < min_h or bh > max_h or bw > 0.96 * w:
                continue
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            # Reject extreme corner watermarks / channel bugs outside centered text band.
            if cy < 0.22 * h and abs(cx - 0.5 * w) > 0.22 * w:
                continue
            if cy > 0.965 * h and abs(cx - 0.5 * w) > 0.30 * w:
                continue
            if bw < 0.14 * w and abs(cx - 0.5 * w) > 0.33 * w:
                continue
            raw.append(_CandBox(f_idx, x0, y0, x1, y1))

    if not raw:
        return []

    # Reject static watermark overlays that sit in the exact same off-center box in >=65% of frames.
    grid_counts: dict[tuple[int, int, int, int], set[int]] = {}
    step = max(8, int(round(0.008 * max(w, h))))
    for box in raw:
        key = (
            int(round(box.x0 / step)),
            int(round(box.y0 / step)),
            int(round(box.x1 / step)),
            int(round(box.y1 / step)),
        )
        grid_counts.setdefault(key, set()).add(box.frame_idx)

    filtered: list[_CandBox] = []
    for box in raw:
        key = (
            int(round(box.x0 / step)),
            int(round(box.y0 / step)),
            int(round(box.x1 / step)),
            int(round(box.y1 / step)),
        )
        freq = len(grid_counts[key]) / float(n_frames)
        off_center = abs(box.cx - 0.5 * w) > 0.20 * w
        if freq >= 0.65 and off_center:
            continue
        filtered.append(box)

    return filtered


def _select_dialogue_band(cands: list[_CandBox], w: int, h: int, n_frames: int) -> list[_CandBox]:
    if not cands:
        return []

    # Require boxes to overlap or sit near the horizontal center of the frame.
    centered = [
        b
        for b in cands
        if (b.x0 <= 0.65 * w and b.x1 >= 0.35 * w) or abs(b.cx - 0.5 * w) <= 0.26 * w
    ]
    pool = centered or cands

    # Cluster into compact vertical bands without chaining across the whole frame.
    pool_sorted = sorted(pool, key=lambda b: b.cy)
    max_gap = max(24.0, 0.085 * h)
    max_band_span = max(80.0, 0.19 * h)
    clusters: list[list[_CandBox]] = []
    for box in pool_sorted:
        if not clusters:
            clusters.append([box])
            continue
        cur = clusters[-1]
        cur_min_y = min(b.y0 for b in cur)
        if abs(box.cy - cur[-1].cy) <= max_gap and (box.y1 - cur_min_y) <= max_band_span:
            cur.append(box)
        else:
            clusters.append([box])

    min_support = 1 if n_frames <= 3 else 2
    best_cluster: list[_CandBox] | None = None
    best_score = -1.0

    for cluster in clusters:
        frame_ids = {b.frame_idx for b in cluster}
        if len(frame_ids) < min_support and len(clusters) > 1:
            continue
        med_cy = float(np.median([b.cy for b in cluster]))
        med_cx = float(np.median([b.cx for b in cluster]))
        center_bonus = max(0.25, 1.0 - abs(med_cx - 0.5 * w) / (0.45 * w))
        # Strong prior for standard lower-third dialogue area (62%..96% height).
        if 0.62 * h <= med_cy <= 0.96 * h:
            pos_weight = 1.8
        elif 0.50 * h <= med_cy < 0.62 * h:
            pos_weight = 1.1
        else:
            pos_weight = 0.50
        score = float(len(frame_ids)) * center_bonus * pos_weight
        if score > best_score:
            best_score = score
            best_cluster = cluster

    return best_cluster or clusters[-1]


def detect_dialogue_zones(
    video_path: str | Path,
    *,
    sample_count: int = 22,
    device: str = "auto",
    is_cancelled: Callable[[], bool] | None = None,
    progress: Callable[[str, int, int, str], None] | None = None,
) -> list[Zone]:
    """Detect the main dialogue subtitle zone(s) from a video in ~1-3 s on CPU.

    Returns ``[Zone(name="Dialogues", ...)]`` or ``[]`` when no dialogue text is found.
    """
    t0 = time.perf_counter()
    frames, w, h = _sample_keyframes(
        video_path,
        sample_count=sample_count,
        is_cancelled=is_cancelled,
        progress=progress,
    )
    if not frames or w <= 0 or h <= 0:
        return []

    if is_cancelled is not None and is_cancelled():
        raise InterruptedError("Auto-detect cancelled")
    if progress is not None:
        progress("Auto-detecting zones", len(frames), len(frames), "Detecting dialogue band…")

    polys = _detect_boxes(frames, device=device, limit_side=640)
    cands = _filter_candidates(polys, w, h)
    band = _select_dialogue_band(cands, w, h, len(frames))
    if not band:
        return []

    y0s = [b.y0 for b in band]
    y1s = [b.y1 for b in band]
    x0s = [b.x0 for b in band]
    x1s = [b.x1 for b in band]
    med_line_h = float(np.median([b.h for b in band]))

    raw_y0 = float(np.percentile(y0s, 10))
    raw_y1 = float(np.percentile(y1s, 90))
    band_span_h = raw_y1 - raw_y0

    # Ensure headroom above sampled single-line dialogues for 2-line stacked dialogue.
    if band_span_h < 1.85 * med_line_h:
        pad_top = max(24.0, 1.15 * med_line_h, 0.045 * h)
    else:
        pad_top = max(16.0, 0.45 * med_line_h, 0.020 * h)
    pad_bot = max(14.0, 0.42 * med_line_h, 0.018 * h)

    y0 = max(0, int(round(raw_y0 - pad_top)))
    y1 = min(h, int(round(raw_y1 + pad_bot)))
    min_zone_h = min(int(0.28 * h), max(int(0.11 * h), int(round(med_line_h * 2.5))))
    if y1 - y0 < min_zone_h:
        grow = min_zone_h - (y1 - y0)
        y0 = max(0, y0 - int(round(grow * 0.65)))
        y1 = min(h, y0 + min_zone_h)
        if y1 - y0 < min_zone_h:
            y0 = max(0, y1 - min_zone_h)

    obs_x0 = float(np.percentile(x0s, 5))
    obs_x1 = float(np.percentile(x1s, 95))
    med_cx = float(np.median([b.cx for b in band]))
    is_centered = abs(med_cx - 0.5 * w) <= 0.14 * w
    center_x = 0.5 * w if is_centered else med_cx
    min_zone_w = min(w, int(round(0.82 * w)))
    pad_x = max(48.0, 0.10 * w)
    zone_w = min(w, max(min_zone_w, int(round((obs_x1 - obs_x0) + 2 * pad_x))))
    x0 = max(0, min(w - zone_w, int(round(center_x - 0.5 * zone_w))))

    zone = Zone(
        name="Dialogues",
        x=int(x0),
        y=int(y0),
        w=int(max(16, min(w - x0, zone_w))),
        h=int(max(16, min(h - y0, y1 - y0))),
        style=StyleSpec(name="Dialogues", alignment=2),
    )
    elapsed = time.perf_counter() - t0
    _ = elapsed
    return [zone]
