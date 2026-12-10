"""Adaptive typographic profile per zone to detect and isolate foreign scene text.

Automatically learns the actual proportions (letter height and vertical baseline) of
reliable dialogue lines in each zone. When a zone uses a consistent band and font size
(e.g., fixed dialogue subtitles), out-of-style readings (title-card notes, scene signs
in a different typeface, or displaced flashes) are tagged with ``zone_outlier`` for
strict validation, and very brief displaced flashes are reversibly discarded. In
multi-position zones (e.g., previews/trailers) it adapts by automatically relaxing the
spatial filter.
"""
from __future__ import annotations

from dataclasses import dataclass

from qiroocr.models import ExtractedSub


@dataclass(frozen=True)
class ZoneProfile:
    med_h: float
    p05_h: float
    p95_h: float
    iqr_h: float
    med_y: float
    p05_y: float
    p95_y: float
    iqr_y: float
    tight_y: bool
    tight_h: bool
    samples: int


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(pos)
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def box_metrics(boxes) -> tuple[float, float, float] | None:
    """Return ``(mean_height, mean_center_y, mean_center_x)`` or ``None``."""
    if not boxes:
        return None
    hs, ys, xs = [], [], []
    for box in boxes:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        if isinstance(box[0], (list, tuple)):
            bx = [float(p[0]) for p in box]
            by = [float(p[1]) for p in box]
            x0, x1 = min(bx), max(bx)
            y0, y1 = min(by), max(by)
        elif all(isinstance(v, (int, float)) for v in box[:4]):
            x0, y0, x1, y1 = (float(v) for v in box[:4])
        else:
            continue
        h = y1 - y0
        if h > 0:
            hs.append(h)
            ys.append((y0 + y1) * 0.5)
            xs.append((x0 + x1) * 0.5)
    if not hs:
        return None
    return sum(hs) / len(hs), sum(ys) / len(ys), sum(xs) / len(xs)


def learn_zone_profile(subs: list[ExtractedSub], min_samples: int = 15) -> ZoneProfile | None:
    """Learn the baseline typographic profile from reliable zone dialogue lines."""
    hs: list[float] = []
    ys: list[float] = []
    for sub in subs:
        if sub.deleted or sub.edited or sub.event_kind != "dialogue":
            continue
        if "\n" in (sub.text or "").strip():
            continue
        if (sub.frame_end - sub.frame_start + 1) < 6 or float(sub.confidence or 0.0) < 0.85:
            continue
        metrics = box_metrics(sub.boxes)
        if metrics is None:
            continue
        h, y, _ = metrics
        hs.append(h)
        ys.append(y)
    if len(hs) < min_samples:
        return None
    hs.sort()
    ys.sort()
    med_h = _quantile(hs, 0.5)
    p05_h = _quantile(hs, 0.05)
    p95_h = _quantile(hs, 0.95)
    iqr_h = _quantile(hs, 0.75) - _quantile(hs, 0.25)
    med_y = _quantile(ys, 0.5)
    p05_y = _quantile(ys, 0.05)
    p95_y = _quantile(ys, 0.95)
    iqr_y = _quantile(ys, 0.75) - _quantile(ys, 0.25)
    tight_y = (p95_y - p05_y) <= max(12.0, 0.25 * med_h) and iqr_y <= max(4.0, 0.10 * med_h)
    tight_h = (p95_h - p05_h) <= 0.45 * med_h
    return ZoneProfile(
        med_h=med_h, p05_h=p05_h, p95_h=p95_h, iqr_h=iqr_h,
        med_y=med_y, p05_y=p05_y, p95_y=p95_y, iqr_y=iqr_y,
        tight_y=tight_y, tight_h=tight_h, samples=len(hs),
    )


def analyze_zone_style(
    by_zone: dict,
    fps: float,
    cfg: dict | None = None,
    sign_zone: str = "__automatic_signs__",
) -> int:
    """Tag typographic outliers and reversibly discard displaced flashes."""
    if not (cfg or {}).get("zone_style_filter", True):
        return 0
    fps = fps or 25.0
    short_flash_max = max(4, round(0.16 * fps))
    long_limit = max(30, round(1.2 * fps))
    removed = 0
    for zid, subs in by_zone.items():
        if zid == sign_zone:
            continue
        prof = learn_zone_profile(subs)
        if prof is None:
            continue
        for sub in subs:
            if sub.deleted or sub.edited or sub.event_kind != "dialogue":
                continue
            metrics = box_metrics(sub.boxes)
            if metrics is None:
                continue
            h, y, _ = metrics
            dur = sub.frame_end - sub.frame_start + 1
            y_off = abs(y - prof.med_y)
            h_ratio = h / prof.med_h if prof.med_h > 0 else 1.0
            is_y_out = prof.tight_y and y_off > max(8.0, 3.5 * max(prof.iqr_y, 2.0))
            is_h_out = prof.tight_h and (h_ratio < 0.65 or h_ratio > 1.45)
            is_extreme_h = (not prof.tight_h) and (h_ratio < 0.60 or h_ratio > 1.65) and dur <= long_limit
            reasons = []
            if is_y_out:
                reasons.append("y_offset")
            if is_h_out:
                reasons.append("height_outlier")
            if is_extreme_h:
                reasons.append("extreme_height")
            if not reasons:
                continue
            sub.validation["zone_outlier"] = {
                "y_off": round(y_off, 1),
                "h_ratio": round(h_ratio, 2),
                "tight_y": prof.tight_y,
                "tight_h": prof.tight_h,
                "reasons": reasons,
            }
            if is_y_out and dur <= short_flash_max:
                if not sub.original:
                    sub.original = sub.snapshot()
                sub.discard("out_of_style")
                sub.flagged = "Discarded: flash outside subtitle baseline; restorable"
                removed += 1
    return removed
