"""Prepare crops sent to Google Lens.

Shared by both Lens passes (low-confidence review and language cleanup). The zone is
cropped from the source frame, tightened around detected OCR boxes, and enlarged when
small to maximize Lens recognition accuracy.
"""
from __future__ import annotations

import cv2
import numpy as np

from qiroocr.models import ExtractedSub, Zone


def crop_for(cap, sub: ExtractedSub, zone: Zone, lens_cfg: dict) -> np.ndarray | None:
    """Return a crop ready to send, or None if the frame cannot be read."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, sub.best_frame)
    if hasattr(cap, "read_crop"):
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w > 0 and h > 0:
            x, y, zw, zh = zone.clamped(w, h)
            if zw <= 0 or zh <= 0:
                return None
            ok, crop = cap.read_crop(x, y, zw, zh)
            if not ok or crop is None or crop.size == 0:
                return None
        else:
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            fh, fw = frame.shape[:2]
            x, y, zw, zh = zone.clamped(fw, fh)
            crop = frame[y:y + zh, x:x + zw]
    else:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        fh, fw = frame.shape[:2]
        x, y, zw, zh = zone.clamped(fw, fh)
        crop = frame[y:y + zh, x:x + zw]
    if crop.size == 0:
        return None

    if lens_cfg.get("tight_crop", True) and sub.boxes:
        from qiroocr.extraction.signs import boxes_for
        boxes=boxes_for(sub,sub.best_frame) if sub.event_kind=="sign" else sub.boxes
        crop = tighten(crop, boxes, int(lens_cfg.get("crop_padding", 12)))

    min_h = int(lens_cfg.get("min_height", 64))
    if min_h and crop.shape[0] < min_h:
        factor = min_h / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * factor), min_h),
                          interpolation=cv2.INTER_CUBIC)
    return crop


def tighten(crop: np.ndarray, boxes: list, padding: int) -> np.ndarray:
    """Tighten around OCR-detected bounding boxes in crop coordinates."""
    xs: list[float] = []
    ys: list[float] = []
    for box in boxes:
        for point in box:
            try:
                xs.append(float(point[0]))
                ys.append(float(point[1]))
            except (TypeError, IndexError, ValueError):
                return crop
    if not xs or not ys:
        return crop

    h, w = crop.shape[:2]
    x0 = max(0, int(min(xs)) - padding)
    y0 = max(0, int(min(ys)) - padding)
    x1 = min(w, int(max(xs)) + padding)
    y1 = min(h, int(max(ys)) + padding)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return crop
    return crop[y0:y1, x0:x1]


def cleanup_dir(directory) -> None:
    """Remove the temporary crop directory if it still exists."""
    try:
        for item in directory.glob("*"):
            item.unlink(missing_ok=True)
        directory.rmdir()
    except OSError:
        pass
