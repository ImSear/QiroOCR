"""Fast local scanner (no Gemini required) to detect, track, and refine signs.

5-phase local pipeline (optimized for CPU/VPS and GPU with no quality loss):
1. Coarse NONREF scan with pre-gate temporal skipping (<0.05 ms), QiroSign Vision, and detection
   cropped to tight heatmap ROIs (excluding dialogue areas before DBNet/CTC) plus visual
   locking of active tracks to avoid re-running OCR on static signs.
2. Filtering of corner logos/watermarks, out-of-language noise, and brief flashes.
3. Exact start/end refinement in a single pass across merged windows (without OCR).
4. Native re-OCR backed by in-RAM ROI caching (zero re-decoding on cache hits) and deduplication
   of visually identical samples.
5. Final merging of contiguous repeated segments and ``\\an1..9`` spatial alignment estimation.
"""
from __future__ import annotations

from collections import OrderedDict
import math
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

from qiroocr.extraction.credits import CREDIT_WORDS
from qiroocr.extraction.hardware import resolve_perf_profile
from qiroocr.extraction.pipeline import _merge_spans, ExtractionCancelled
from qiroocr.extraction.postprocess import fold
from qiroocr.extraction.sign_gate import (
    SignGatekeeper,
    gate_available,
    heatmap_rois,
    stream_gated_frames_nonref,
    uncovered_heatmap_rois,
)
from qiroocr.extraction.signs import (
    SIGN_ZONE,
    SignTracker,
    _join_lines,
    format_card_lines,
    infer_layout,
    overlap,
    rect,
    sign_zone,
)
from qiroocr.extraction.timeline import AvCapture
from qiroocr.extraction import time_utils as vc_utils
from qiroocr.models import ExtractedSub, normalize_ranges, parse_time

_WATERMARK_RE = (
    "腾讯视频", "优酷", "爱奇艺", "哔哩哔哩", "芒果tv", "wetv", "全网独播",
    "小红书", "独家热播", "抢先看", "合作平台",
)
_PROMO_SIGN_RE = re.compile(
    r"扫描二维码|微信公众号|独家热播|每周.{0,4}点|抢先看|首席内容合作平台|小红书|仅供参考"
)

_STAFF_LEGAL_RE = re.compile(
    r"网络剧片发行许可证|网动审字|版权声明|版权申明|商品化权|著作权归属|不得擅自|追究侵权|"
    r"全网独播|联合出品|出品人|总监制|总策划|总制片|制片人|执行导演|总导演|"
    r"动作导演|配音导演|美术指导|剪辑指导|声音指导|动画总监|视效总监|音乐总监|"
    r"美术监修|营销统筹|运营统筹|原著|监制|承制|出品|"
    r"网络视听|网络祝听|制作机构|制作总监|技术总监|资产总监|资产指导|视觉指导|"
    r"材质指导|毛发指导|解算指导|特效指导|绑定指导|角色特效|后期指导|项目制片|"
    r"执行制片|商务制片|商业统筹|品牌运营|总编审|编剧|导演组|导演|监督|统筹|"
    r"片头曲|片尾曲|主题曲|广告|邀您观看|功能主治|有限公司|影业|神漫文化|天使文化|"
    r"中影年年|星阅辰石|扫码追番|点此支付|小程序一键|先缴费"
)
_CREDIT_EXACT = {"网络", "网", "製作", "制作", "演出", "后期", "美术", "策划", "原力"}
_LEGAL_LONG_RE = re.compile(r"有限公司|版权|许可|授权")


def _cjk_count(text: str) -> int:
    return sum(1 for c in (text or "") if "\u4e00" <= c <= "\u9fff")


def _has_cjk(text: str) -> bool:
    return _cjk_count(text) > 0


def _ts_to_frame(ts: str, info) -> int:
    """Convert a timestamp to a frame index respecting VFR timelines."""
    if info.timeline:
        return info.timeline.index(parse_time(ts))
    return vc_utils.get_frame_index(ts, info.fps or 25.0)


def _resolve_scan_spans(info, dialogue_zones: list, cfg) -> list[tuple[int, int]]:
    g = cfg.globals if hasattr(cfg, "globals") else dict(cfg or {})
    signs_cfg = dict(cfg.signs if hasattr(cfg, "signs") else (cfg.get("signs", {}) if isinstance(cfg, dict) else {}))
    if signs_cfg.get("enabled") is False:
        return []
    max_frame = max(0, info.num_frames - 1)
    time_mode = str(signs_cfg.get("time_mode") or "global").strip().lower()
    if time_mode == "custom":
        s_ranges_raw = signs_cfg.get("ranges")
        if not s_ranges_raw:
            s_start = str(signs_cfg.get("time_start") or "").strip()
            s_end = str(signs_cfg.get("time_end") or "").strip()
            if s_start or s_end:
                s_ranges_raw = [{"start": s_start or "00:00:00", "end": s_end}]
            else:
                s_ranges_raw = []
        s_ranges = normalize_ranges(s_ranges_raw)
        if not s_ranges:
            return [(0, max_frame)]
        custom_spans: list[tuple[int, int]] = []
        for st, en in s_ranges:
            f0 = max(0, _ts_to_frame(st or "00:00:00", info))
            f1 = min(max_frame, _ts_to_frame(en, info)) if en else max_frame
            if f1 >= f0:
                custom_spans.append((f0, f1))
        return _merge_spans(custom_spans) if custom_spans else []

    g_ranges = normalize_ranges(g.get("ranges") or (
        [{"start": g.get("time_start", "00:00:00"), "end": g.get("time_end", "")}]
        if (g.get("time_start") or g.get("time_end")) else []
    ))
    if g_ranges:
        g_spans: list[tuple[int, int]] = []
        for st, en in g_ranges:
            f0 = max(0, _ts_to_frame(st or "00:00:00", info))
            f1 = min(max_frame, _ts_to_frame(en, info)) if en else max_frame
            if f1 >= f0:
                g_spans.append((f0, f1))
        return _merge_spans(g_spans) if g_spans else []

    raw_spans: list[tuple[int, int]] = []
    scan_only = bool(g.get("scan_only")) or not dialogue_zones
    if not scan_only:
        for z in dialogue_zones:
            if not getattr(z, "enabled", True):
                continue
            ranges = normalize_ranges(getattr(z, "ranges", None) or (
                [{"start": getattr(z, "time_start", ""), "end": getattr(z, "time_end", "")}]
                if (getattr(z, "time_start", "") or getattr(z, "time_end", "")) else []
            ))
            if not ranges:
                raw_spans.append((0, max_frame))
            else:
                for st, en in ranges:
                    f0 = max(0, _ts_to_frame(st or "00:00:00", info))
                    f1 = min(max_frame, _ts_to_frame(en, info)) if en else max_frame
                    if f1 >= f0:
                        raw_spans.append((f0, f1))
    return _merge_spans(raw_spans) if raw_spans else [(0, max_frame)]


def _dialogue_exclusions(dialogue_zones: list, width: int, height: int) -> list[tuple[int, int, int, int]]:
    rects = []
    for z in dialogue_zones or []:
        if not getattr(z, "enabled", True) or getattr(z, "id", "") == SIGN_ZONE:
            continue
        zx, zy, zw, zh = z.clamped(width, height)
        if zw > 0 and zh > 0:
            rects.append((max(0, zx - 4), max(0, zy - 4), min(width, zx + zw + 4), min(height, zy + zh + 4)))
    return rects


def _box_in_dialogue(bounds, dlg_rects: list[tuple[int, int, int, int]]) -> bool:
    area = max(1.0, (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]))
    for dx0, dy0, dx1, dy1 in dlg_rects:
        inter = max(0.0, min(bounds[2], dx1) - max(bounds[0], dx0)) * max(0.0, min(bounds[3], dy1) - max(bounds[1], dy0))
        if inter / area >= 0.45:
            return True
    return False


def _mask_dialogue_in_crop(
    crop: np.ndarray,
    rx0: int,
    ry0: int,
    dlg_rects: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """Mask out dialogue regions intersecting the crop to avoid wasted DBNet/CTC work."""
    if not dlg_rects or crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    rx1, ry1 = rx0 + w, ry0 + h
    masked = None
    for dx0, dy0, dx1, dy1 in dlg_rects:
        ix0 = max(rx0, dx0)
        iy0 = max(ry0, dy0)
        ix1 = min(rx1, dx1)
        iy1 = min(ry1, dy1)
        if ix1 > ix0 and iy1 > iy0:
            if masked is None:
                masked = crop.copy()
            masked[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0] = 0
    return masked if masked is not None else crop


def _luma_thumb(view, dlg_rects: list[tuple[int, int, int, int]], width: int, height: int) -> np.ndarray:
    y_plane = view.luma(0, 0, width, height)
    if width >= 960 and height >= 540:
        y_plane = y_plane[::4, ::4]
    small = cv2.resize(y_plane, (160, 90), interpolation=cv2.INTER_AREA)
    if dlg_rects:
        sx, sy = 160.0 / max(1, width), 90.0 / max(1, height)
        for dx0, dy0, dx1, dy1 in dlg_rects:
            x0, x1 = max(0, int(dx0 * sx)), min(160, int(math.ceil(dx1 * sx)))
            y0, y1 = max(0, int(dy0 * sy)), min(90, int(math.ceil(dy1 * sy)))
            small[y0:y1, x0:x1] = 0
    return small


def _scene_static(prev_thumb: np.ndarray | None, thumb: np.ndarray) -> bool:
    if prev_thumb is None or prev_thumb.shape != thumb.shape:
        return False
    diff = cv2.absdiff(thumb, prev_thumb)
    if float(diff.mean()) > 1.2:
        return False
    # Check per-block local max in 15x16 px tiles so small signs on a static background are not missed.
    blocks = diff.reshape(6, 15, 10, 16).mean(axis=(1, 3))
    return float(blocks.max()) < 4.0


def _sign_alignment(bounds, width: int, height: int) -> int:
    cx = (bounds[0] + bounds[2]) * 0.5
    cy = (bounds[1] + bounds[3]) * 0.5
    col = 0 if cx < width * 0.36 else (2 if cx > width * 0.64 else 1)
    row = 0 if cy < height * 0.34 else (2 if cy > height * 0.66 else 1)
    return (2 - row) * 3 + col + 1  # 7 8 9 / 4 5 6 / 1 2 3


class _SignRoiCache:
    """Bounded in-RAM cache of per-frame BGR crops to avoid redundant video decodes."""

    def __init__(self, max_bytes: int = 96 * 1024 * 1024) -> None:
        self._max_bytes = max(8 * 1024 * 1024, int(max_bytes))
        self._items: OrderedDict[int, list[tuple[int, int, int, int, np.ndarray]]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    def put(self, f_idx: int, rx0: int, ry0: int, rx1: int, ry1: int, bgr: np.ndarray) -> None:
        if bgr is None or bgr.size == 0:
            return
        sz = int(bgr.nbytes)
        if sz > self._max_bytes // 4:
            return
        f_key = int(f_idx)
        entries = self._items.get(f_key)
        if entries is not None:
            for ex0, ey0, ex1, ey1, _ in entries:
                if ex0 <= rx0 and ey0 <= ry0 and ex1 >= rx1 and ey1 >= ry1:
                    self._items.move_to_end(f_key)
                    return
            entries.append((rx0, ry0, rx1, ry1, bgr))
            self._items.move_to_end(f_key)
        else:
            self._items[f_key] = [(rx0, ry0, rx1, ry1, bgr)]
        self._bytes += sz
        while self._items and self._bytes > self._max_bytes:
            _, evicted = self._items.popitem(last=False)
            for _x0, _y0, _x1, _y1, arr in evicted:
                self._bytes -= int(arr.nbytes)

    def get_crop(self, f_idx: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
        f_key = int(f_idx)
        entries = self._items.get(f_key)
        if not entries:
            self.misses += 1
            return None
        for ex0, ey0, ex1, ey1, arr in entries:
            if ex0 <= x0 and ey0 <= y0 and ex1 >= x1 and ey1 >= y1:
                self._items.move_to_end(f_key)
                self.hits += 1
                return arr[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0]
        self.misses += 1
        return None

    def pick_sample_frames(
        self,
        f_start: int,
        f_end: int,
        targets: list[int],
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        max_delta: int,
    ) -> list[int]:
        """Replace each target frame with a nearby cached frame inside the span if available."""
        covering = [
            f for f, entries in self._items.items()
            if f_start <= f <= f_end and any(ex0 <= x0 and ey0 <= y0 and ex1 >= x1 and ey1 >= y1 for ex0, ey0, ex1, ey1, _ in entries)
        ]
        if not covering:
            return targets
        picked: list[int] = []
        used: set[int] = set()
        for t in targets:
            best = min(covering, key=lambda f: abs(f - t))
            chosen = best if abs(best - t) <= max_delta else t
            if chosen not in used:
                used.add(chosen)
                picked.append(chosen)
        return sorted(picked)

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0


def _extract_luma_box(src, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
    if src is None or x1 <= x0 or y1 <= y0:
        return None
    if hasattr(src, "luma"):
        return src.luma(x0, y0, x1, y1)
    crop = src[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop


def _extract_bgr_box(src, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
    if src is None or x1 <= x0 or y1 <= y0:
        return None
    if hasattr(src, "crop_bgr"):
        return src.crop_bgr(x0, y0, x1, y1)
    crop = src[y0:y1, x0:x1]
    return crop if crop.size > 0 else None


def _roi_lock_signature(crop: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Strict structural signature (32x32 + normalized high-pass + 4x4 grid) for track locking."""
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = small - cv2.GaussianBlur(small, (5, 5), 0)
    norm = float(np.linalg.norm(hp))
    if norm <= 1e-3:
        return None
    grid = small.reshape(4, 8, 4, 8).mean(axis=(1, 3))
    return small, hp / norm, grid


def _roi_lock_matches(
    ref_sig: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    cand_sig: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    *,
    cos_thr: float = 0.72,
    luma_thr: float = 24.0,
    grid_thr: float = 42.0,
    strict_cos: float = 0.88,
) -> bool:
    if ref_sig is None or cand_sig is None:
        return False
    ref_small, ref_hp, ref_grid = ref_sig
    cand_small, cand_hp, cand_grid = cand_sig
    cos = float((ref_hp * cand_hp).sum())
    # If structural stroke correlation is very high (>=0.88), lock even over a dynamic background.
    if cos >= strict_cos:
        return True
    if cos < cos_thr:
        return False
    if float(np.abs(ref_small - cand_small).mean()) > luma_thr:
        return False
    if float(np.abs(ref_grid - cand_grid).max()) > grid_thr:
        return False
    return True


def _dedup_roi_rows(rows: list) -> list:
    """Remove duplicate detections produced by overlapping ROIs on the same frame."""
    if len(rows) <= 1:
        return rows
    ordered = sorted(rows, key=lambda r: float(r[1][1]), reverse=True)
    kept: list = []
    kept_bounds: list[tuple[float, float, float, float]] = []
    for row in ordered:
        b = rect(row[0])
        dup = False
        for kb in kept_bounds:
            if overlap(b, kb) >= 0.45:
                dup = True
                break
        if not dup:
            kept.append(row)
            kept_bounds.append(b)
    return kept


def filter_sign_tracks(
    subs: list[ExtractedSub],
    width: int,
    height: int,
    fps: float,
    total_scan_frames: int,
    lang: str,
    signs_cfg: dict,
) -> list[ExtractedSub]:
    """Filter watermarks, foreign-script noise, scrolling credits, and unreliable flashes."""
    chinese_only = bool(signs_cfg.get("chinese_only", True)) and str(lang or "ch").lower().startswith("ch")
    filter_wm = bool(signs_cfg.get("filter_watermarks", True))
    persist_limit = max(round(90.0 * (fps or 25.0)), round(0.35 * max(1, total_scan_frames)))

    kept: list[ExtractedSub] = []
    for sub in subs:
        if sub.deleted:
            continue
        text = (sub.text or "").strip()
        if not text:
            continue
        compact = "".join(text.split())
        cjk_n = _cjk_count(compact)
        if chinese_only and cjk_n == 0:
            continue

        bounds = rect([p for box in sub.boxes for p in box]) if sub.boxes else (0, 0, width, height)
        cy = (bounds[1] + bounds[3]) * 0.5
        in_corner = cy < height * 0.16 or cy > height * 0.86
        dur_frames = sub.frame_end - sub.frame_start + 1

        if filter_wm:
            low = compact.casefold()
            if _PROMO_SIGN_RE.search(compact):
                continue
            if in_corner and len(compact) <= 10 and any(w in low for w in _WATERMARK_RE):
                continue
            if in_corner and len(compact) <= 8 and dur_frames >= persist_limit:
                continue
            if compact in _CREDIT_EXACT or _STAFF_LEGAL_RE.search(compact):
                continue
            if len(compact) > 45 and _LEGAL_LONG_RE.search(compact):
                continue

        # Drop unreliable or brief isolated single-CJK-character glyphs.
        if cjk_n <= 1 and len(compact) <= 1:
            if float(sub.confidence or 0.0) < 0.96 or dur_frames < round(1.2 * (fps or 25.0)):
                continue

        # Drop fleeting single-frame noise with low confidence and < 2 CJK characters.
        if len(sub.candidates) <= 1 and sub.frame_start == sub.frame_end and float(sub.confidence or 0.0) < 0.86 and cjk_n < 2:
            continue

        # Vertically scrolling credits detected as a standalone sign.
        if CREDIT_WORDS.search(compact) and sub.track and len(sub.track) >= 2:
            dy = sub.track[-1]["y"] - sub.track[0]["y"]
            if dy < -18 and dur_frames <= round(1.5 * (fps or 25.0)):
                continue

        kept.append(sub)
    return kept


def _edge_signature(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    hp = small - cv2.GaussianBlur(small, (5, 5), 0)
    norm = float(np.linalg.norm(hp))
    return small, (hp / norm if norm > 1e-3 else np.zeros_like(hp))


def _sig_matches(ref_sig, cand_sig) -> bool:
    if ref_sig is None or cand_sig is None:
        return False
    ref_small, ref_hp = ref_sig
    cand_small, cand_hp = cand_sig
    cos = float((ref_hp * cand_hp).sum())
    luma_diff = float(np.abs(ref_small - cand_small).mean())
    return cos >= 0.55 and luma_diff <= 28.0


def refine_sign_boundaries_fast(
    cap: AvCapture,
    subs: list[ExtractedSub],
    stride: int,
    fps: float,
    min_frame: int,
    max_frame: int,
    signs_cfg: dict,
    is_cancelled=None,
) -> list[ExtractedSub]:
    """Refine start/end frames in a single pass across merged windows (zero GOP back-seeks)."""
    if not subs:
        return []
    w = int(cap.get(3) or 1920)
    h = int(cap.get(4) or 1080)
    search_pad = max(stride * 2, 4)
    min_dur_frames = max(2, round(float(signs_cfg.get("min_duration_s", 0.28)) * (fps or 25.0)))
    use_view = hasattr(cap, "read_view")

    def _roi_box(boxes) -> tuple[int, int, int, int]:
        b = rect([p for box in boxes for p in box])
        x0 = max(0, int(b[0]) - 20)
        y0 = max(0, int(b[1]) - 16)
        x1 = min(w, int(math.ceil(b[2])) + 20)
        y1 = min(h, int(math.ceil(b[3])) + 16)
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    ordered = sorted(subs, key=lambda s: (s.frame_start, s.frame_end))
    specs: list[tuple[int, int, int, tuple[int, int, int, int], int, int, tuple[int, int, int, int]]] = []
    windows_raw: list[tuple[int, int]] = []
    start_sigs: dict[int, dict[int, object]] = {}
    end_sigs: dict[int, dict[int, object]] = {}

    for idx, sub in enumerate(ordered):
        if not sub.boxes:
            continue
        start_boxes = sub.track[0]["boxes"] if sub.track and "boxes" in sub.track[0] else sub.boxes
        end_boxes = sub.track[-1]["boxes"] if sub.track and "boxes" in sub.track[-1] else sub.boxes
        s_roi = _roi_box(start_boxes)
        e_roi = _roi_box(end_boxes)
        lo_start = max(min_frame, sub.frame_start - search_pad)
        hi_end = min(max_frame, sub.frame_end + search_pad)
        specs.append((idx, lo_start, sub.frame_start, s_roi, sub.frame_end, hi_end, e_roi))
        start_sigs[idx] = {}
        end_sigs[idx] = {}
        windows_raw.append((lo_start, sub.frame_start))
        windows_raw.append((sub.frame_end, hi_end))

    if use_view and windows_raw:
        merged_windows = _merge_spans(windows_raw)
        for w0, w1 in merged_windows:
            if is_cancelled and is_cancelled():
                raise ExtractionCancelled()
            active = [sp for sp in specs if not (sp[2] < w0 or sp[1] > w1) or not (sp[5] < w0 or sp[4] > w1)]
            cap.set(1, w0)
            for f in range(w0, w1 + 1):
                if is_cancelled and is_cancelled():
                    raise ExtractionCancelled()
                ok, view = cap.read_view()
                if not ok or view is None:
                    continue
                for idx, lo_s, fs, (sx, sy, sw, sh), fe, hi_e, (ex, ey, ew, eh) in active:
                    if lo_s <= f <= fs:
                        start_sigs[idx][f] = _edge_signature(view.luma(sx, sy, sx + sw, sy + sh))
                    if fe <= f <= hi_e:
                        end_sigs[idx][f] = _edge_signature(view.luma(ex, ey, ex + ew, ey + eh))
    elif windows_raw:
        for idx, lo_s, fs, (sx, sy, sw, sh), fe, hi_e, (ex, ey, ew, eh) in specs:
            if is_cancelled and is_cancelled():
                raise ExtractionCancelled()
            cap.set(1, lo_s)
            for f in range(lo_s, fs + 1):
                ok, crop = cap.read_crop(sx, sy, sw, sh)
                start_sigs[idx][f] = _edge_signature(crop) if ok and crop is not None else None
            cap.set(1, fe)
            for f in range(fe, hi_e + 1):
                ok, crop = cap.read_crop(ex, ey, ew, eh)
                end_sigs[idx][f] = _edge_signature(crop) if ok and crop is not None else None

    kept: list[ExtractedSub] = []
    spec_by_idx = {sp[0]: sp for sp in specs}
    for idx, sub in enumerate(ordered):
        if idx not in spec_by_idx:
            kept.append(sub)
            continue
        _idx, lo_s, fs, _sr, fe, hi_e, _er = spec_by_idx[idx]
        s_map = start_sigs[idx]
        e_map = end_sigs[idx]
        s_sig = s_map.get(fs)
        new_start = fs
        if s_sig is not None:
            for f in range(fs - 1, lo_s - 1, -1):
                if _sig_matches(s_sig, s_map.get(f)):
                    new_start = f
                else:
                    break

        e_sig = e_map.get(fe)
        new_end = fe
        if e_sig is not None:
            misses = 0
            for f in range(fe + 1, hi_e + 1):
                if _sig_matches(e_sig, e_map.get(f)):
                    new_end = f
                    misses = 0
                else:
                    misses += 1
                    if misses >= 2:
                        break

        sub.frame_start = min(new_start, sub.frame_end)
        sub.frame_end = max(new_end, sub.frame_start)
        if sub.frame_end - sub.frame_start + 1 < min_dur_frames:
            continue
        sub.validation["temporal"] = {
            "proposed_start": sub.frame_start,
            "proposed_end": sub.frame_end,
            "confirmed": True,
            "source": "local_seq_scan",
        }
        sub.validation["temporal_complete"] = True
        kept.append(sub)
    return kept


def re_ocr_signs_native(
    cap: AvCapture,
    subs: list[ExtractedSub],
    dlg_rects: list[tuple[int, int, int, int]],
    lang: str,
    pool,
    width: int,
    height: int,
    signs_cfg: dict,
    is_cancelled=None,
    *,
    roi_cache: _SignRoiCache | None = None,
    stride: int = 11,
) -> None:
    """Re-lee cada cartel sobre su recorte ROI a resolucion nativa 1080p en un lote."""
    if not subs or not bool(signs_cfg.get("native_roi_reocr", True)):
        return
    min_conf = float(signs_cfg.get("min_confidence", 0.75))
    chinese_only = bool(signs_cfg.get("chinese_only", True)) and str(lang or "ch").lower().startswith("ch")
    use_view = hasattr(cap, "read_view")
    two_samples = len(subs) > 40

    # Cada solicitud: (f_idx, sub_idx, rx0, ry0, rw, rh, scale, inner_rel_box)
    requests: list[tuple[int, int, int, int, int, int, float, tuple[int, int, int, int]]] = []
    raw_by_sub: dict[int, list[tuple[int, int, int, float, np.ndarray, tuple[int, int, int, int]]]] = {}

    for sub_idx, sub in enumerate(subs):
        if is_cancelled and is_cancelled():
            raise ExtractionCancelled()
        if not sub.boxes:
            continue
        b = rect([p for box in sub.boxes for p in box])
        bw = max(1.0, b[2] - b[0])
        bh = max(1.0, b[3] - b[1])
        box_dims = [min(rect(box)[2] - rect(box)[0], rect(box)[3] - rect(box)[1]) for box in sub.boxes]
        tiny = min(box_dims, default=99) < 28 and bw < 350

        pad_x = min(max(48, int(round(bw * 0.8))), max(220, int(round(bh * 3.0))))
        pad_y = min(max(40, int(round(bh * 0.6))), max(180, int(round(bw * 1.2))))
        rx0 = max(0, int(b[0]) - pad_x)
        ry0 = max(0, int(b[1]) - pad_y)
        rx1 = min(width, int(math.ceil(b[2])) + pad_x)
        ry1 = min(height, int(math.ceil(b[3])) + pad_y)
        # Prevent the crop from overlapping dialogue zones when the sign sits above them and overlaps in X.
        for dx0, dy0, dx1, dy1 in dlg_rects:
            if b[2] > dx0 and b[0] < dx1 and b[3] <= dy0 + 8 and ry1 > dy0:
                ry1 = max(int(math.ceil(b[3])) + 8, dy0)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 16 or rh < 16:
            continue
        scale = 1.75 if (min(box_dims, default=99) < 28 and rw < 500) else 1.0

        dur = sub.frame_end - sub.frame_start + 1
        if two_samples:
            sample_frames = sorted({sub.frame_start + dur // 3, max(sub.frame_start, sub.frame_end - dur // 3)})
        else:
            sample_frames = sorted({
                sub.frame_start + dur // 4,
                (sub.frame_start + sub.frame_end) // 2,
                sub.frame_end - dur // 4,
            })
        if roi_cache is not None:
            sample_frames = roi_cache.pick_sample_frames(
                sub.frame_start, sub.frame_end, sample_frames, rx0, ry0, rx1, ry1, max(1, stride // 2)
            )
        inner_rel = (
            max(0, int(b[0]) - rx0),
            max(0, int(b[1]) - ry0),
            min(rw, int(math.ceil(b[2])) - rx0),
            min(rh, int(math.ceil(b[3])) - ry0),
        )
        for f_idx in sample_frames:
            requests.append((f_idx, sub_idx, rx0, ry0, rw, rh, scale, inner_rel))

    requests.sort(key=lambda r: (r[0], r[1]))
    cached_f = -1
    cached_view = None
    for f_idx, sub_idx, rx0, ry0, rw, rh, scale, inner_rel in requests:
        if is_cancelled and is_cancelled():
            raise ExtractionCancelled()
        roi = roi_cache.get_crop(f_idx, rx0, ry0, rx0 + rw, ry0 + rh) if roi_cache is not None else None
        if roi is None:
            if use_view:
                if f_idx != cached_f or cached_view is None:
                    cap.set(1, f_idx)
                    ok, view = cap.read_view()
                    cached_f = f_idx if ok and view is not None else -1
                    cached_view = view if ok and view is not None else None
                if cached_view is None:
                    continue
                roi = cached_view.crop_bgr(rx0, ry0, rx0 + rw, ry0 + rh)
                ok = roi is not None and roi.size > 0
            else:
                cap.set(1, f_idx)
                ok, roi = cap.read_crop(rx0, ry0, rw, rh)
            if not ok or roi is None or roi.size == 0:
                continue
        roi = _mask_dialogue_in_crop(roi, rx0, ry0, dlg_rects)
        raw_by_sub.setdefault(sub_idx, []).append((rx0, ry0, f_idx, scale, roi, inner_rel))

    # Deduplicate visually identical samples within each sign (avoids 3x DBNet+CTC on static signs)
    # while keeping real multi-sampling when fade or motion is present.
    plan: list[tuple[int, int, int, float, int, int]] = []
    crops: list[np.ndarray] = []
    for sub_idx, samples in raw_by_sub.items():
        unique_sigs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        unique_entries: list[list] = []
        for rx0, ry0, f_idx, scale, roi, (ix0, iy0, ix1, iy1) in samples:
            core = roi[iy0:iy1, ix0:ix1] if (ix1 > ix0 and iy1 > iy0) else roi
            sig = _roi_lock_signature(core)
            matched_u = -1
            if sig is not None:
                for u_i, u_sig in enumerate(unique_sigs):
                    if _roi_lock_matches(u_sig, sig, cos_thr=0.90, luma_thr=7.5, grid_thr=14.0, strict_cos=0.95):
                        matched_u = u_i
                        break
            if matched_u >= 0:
                unique_entries[matched_u][5] += 1
            else:
                unique_sigs.append(sig)
                unique_entries.append([rx0, ry0, f_idx, scale, roi, 1])

        for rx0, ry0, f_idx, scale, roi, weight in unique_entries:
            out_roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else roi
            plan.append((sub_idx, rx0, ry0, scale, f_idx, weight))
            crops.append(out_roi)

    if crops:
        all_rows = pool.batch_signs(lang, crops, limit_side=1280, box_thresh=0.45) if hasattr(pool, "batch_signs") else pool.batch(lang, crops)

        def _pick_group(sub_ref: ExtractedSub, rows, scale: float, rx0: int, ry0: int, f_idx: int):
            filtered = []
            for box, (text, score) in rows or []:
                t = (text or "").strip()
                if not t or float(score) < max(0.50, min_conf - 0.15):
                    continue
                full_box = [[p[0] / scale + rx0, p[1] / scale + ry0] for p in box]
                bounds = rect(full_box)
                if _box_in_dialogue(bounds, dlg_rects):
                    continue
                if chinese_only and not _has_cjk(t):
                    continue
                filtered.append((full_box, (t, float(score))))
            if not filtered:
                return None
            sub_b = rect([p for box in sub_ref.boxes for p in box])
            best_grp = None
            best_grp_score = -1.0
            for grp in _join_lines(filtered):
                g_bounds = rect([p for row in grp for p in row[0]])
                g_text, g_desc = format_card_lines(grp)
                g_score = sum(row[1][1] for row in grp) / len(grp)
                ov = overlap(sub_b, g_bounds)
                if ov <= 0.05 and SequenceMatcher(None, fold(sub_ref.text), fold(g_text)).ratio() < 0.4:
                    continue
                rank = ov + g_score + 0.05 * _cjk_count(g_text)
                if rank > best_grp_score:
                    best_grp_score = rank
                    best_grp = (g_text, g_score, [row[0] for row in grp], f_idx, g_desc)
            return best_grp

        by_sub: dict[int, list[tuple[str, float, list, int, bool]]] = {}
        first_crop_by_sub: dict[int, tuple[int, int, float, int, np.ndarray]] = {}
        for idx_crop, ((sub_idx, rx0, ry0, scale, f_idx, weight), rows) in enumerate(zip(plan, all_rows)):
            first_crop_by_sub.setdefault(sub_idx, (rx0, ry0, scale, f_idx, crops[idx_crop]))
            best_grp = _pick_group(subs[sub_idx], rows, scale, rx0, ry0, f_idx)
            if best_grp is not None:
                for _ in range(weight):
                    by_sub.setdefault(sub_idx, []).append(best_grp)

        # CLAHE boost rescue if the best native pass stayed below 0.80.
        rescue_plan: list[tuple[int, int, int, float, int]] = []
        rescue_imgs: list[np.ndarray] = []
        for sub_idx, tup in first_crop_by_sub.items():
            if subs[sub_idx].edited:
                continue
            cur_best = max((r[1] for r in by_sub.get(sub_idx, [])), default=0.0)
            if cur_best >= 0.80:
                continue
            rx0, ry0, sc, f_idx, crop = tup
            boost = _clahe_boost(crop)
            extra_sc = 1.5 if min(boost.shape[:2]) < 160 else 1.0
            if extra_sc != 1.0:
                boost = cv2.resize(boost, None, fx=extra_sc, fy=extra_sc, interpolation=cv2.INTER_CUBIC)
            rescue_plan.append((sub_idx, rx0, ry0, sc * extra_sc, f_idx))
            rescue_imgs.append(boost)

        if rescue_imgs:
            r_rows = (
                pool.batch_signs(lang, rescue_imgs, limit_side=1280, box_thresh=0.32)
                if hasattr(pool, "batch_signs") else pool.batch(lang, rescue_imgs)
            )
            for (sub_idx, rx0, ry0, eff_sc, f_idx), rows in zip(rescue_plan, r_rows):
                best_grp = _pick_group(subs[sub_idx], rows, eff_sc, rx0, ry0, f_idx)
                if best_grp is not None:
                    by_sub.setdefault(sub_idx, []).append(best_grp)

        for sub_idx, readings in by_sub.items():
            sub = subs[sub_idx]
            if sub.edited or not readings:
                continue
            if max(r[1] for r in readings) >= 0.85:
                strong = [r for r in readings if r[1] >= 0.72]
                if strong:
                    readings = strong
            # Prefer a reading corroborated across multiple samples or with more CJK text + higher confidence.
            counts: dict[str, int] = {}
            for txt, *_ in readings:
                key = fold("".join(txt.split()))
                counts[key] = counts.get(key, 0) + 1
            winner = max(
                readings,
                key=lambda r: (
                    counts.get(fold("".join(r[0].split())), 1),
                    1 if r[1] >= 0.80 else 0,
                    _cjk_count(r[0]),
                    r[1],
                ),
            )
            w_text, w_score, w_boxes, w_frame, w_desc = winner
            old_cjk = _cjk_count(sub.text)
            new_cjk = _cjk_count(w_text)
            # Do not replace a strong earlier reading with shorter, low-confidence noise.
            if new_cjk >= old_cjk or w_score > float(sub.confidence or 0.0) + 0.05:
                sub.text = sub.paddle_text = w_text
                sub.confidence = float(w_score)
                sub.boxes = w_boxes
                sub.best_frame = w_frame
                bounds = rect([p for box in w_boxes for p in box])
                sub.position = [bounds[0], bounds[1]]
                sub.validation["sign_desc"] = bool(w_desc)
                sub.validation["sign_align"] = _sign_alignment(bounds, width, height)
                sub.validation["local_fast_sign"] = True
                infer_layout(sub, w_boxes)

    for sub in subs:
        sub.validation["local_fast_sign"] = True
        if sub.boxes and "sign_align" not in sub.validation:
            bounds = rect([p for box in sub.boxes for p in box])
            sub.validation["sign_align"] = _sign_alignment(bounds, width, height)


def _cjk_chars(text: str) -> set[str]:
    return {c for c in (text or "") if "\u4e00" <= c <= "\u9fff"}


def _judge_sign_tracks_with_vision(
    cap: AvCapture,
    subs: list[ExtractedSub],
    width: int,
    height: int,
    signs_cfg: dict,
    *,
    roi_cache: _SignRoiCache | None = None,
) -> list[ExtractedSub]:
    """Visually check with QiroJudge Vision whether a candidate is a logo or dialogue/low sign leak."""
    if not subs or not bool(signs_cfg.get("use_judge_filter", True)):
        return subs
    try:
        from qiroocr.validation.qiro_judge import get_shared_judge
        judge = get_shared_judge()
        if not judge.available:
            return subs
    except Exception:
        return subs

    reqs: list[tuple[int, ExtractedSub, float, float, bool, int, int, int, int]] = []
    for sub in subs:
        if not sub.boxes:
            continue
        x0, y0, x1, y1 = rect([p for b in sub.boxes for p in b])
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        # Especially inspect corners (logos) and the lower band (too-low signs / dialogue leaks).
        in_corner = (cx < width * 0.28 or cx > width * 0.72) and (cy < height * 0.24 or cy > height * 0.78)
        too_low = cy > height * 0.70
        if not (in_corner or too_low):
            continue
        px0 = max(0, int(round(x0)) - 14)
        py0 = max(0, int(round(y0)) - 8)
        px1 = min(width, int(round(x1)) + 14)
        py1 = min(height, int(round(y1)) + 8)
        if px1 <= px0 or py1 <= py0:
            continue
        bf = max(0, int(sub.best_frame if sub.best_frame is not None else sub.frame_start))
        reqs.append((bf, sub, cx, cy, in_corner, px0, py0, px1, py1))

    if not reqs:
        return subs

    # Temporal order so AvCapture sequential windows absorb cache misses cleanly.
    reqs.sort(key=lambda item: item[0])
    crops: list[np.ndarray] = []
    meta: list[tuple[ExtractedSub, float, float, bool]] = []
    for bf, sub, cx, cy, in_corner, px0, py0, px1, py1 in reqs:
        crop = roi_cache.get_crop(bf, px0, py0, px1, py1) if roi_cache is not None else None
        if crop is None:
            cap.set(1, bf)
            ok, crop = cap.read_crop(px0, py0, px1 - px0, py1 - py0)
            if not ok or crop is None or crop.size == 0:
                continue
        if crop.shape[0] > crop.shape[1] * 1.15:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        crops.append(crop)
        meta.append((sub, cx, cy, in_corner))

    if not crops:
        return subs

    preds = judge.predict_batch(crops)
    rejected: set[int] = set()
    filter_wm = bool(signs_cfg.get("filter_watermarks", True))
    for (sub, cx, cy, in_corner), pred in zip(meta, preds):
        in_center_x = (width * 0.15) <= cx <= (width * 0.85)
        is_extreme_bottom = cy > height * 0.88
        cjk_n = _cjk_count(sub.text)
        high_cjk_conf = cjk_n >= 2 and float(sub.confidence or 0.0) >= 0.85
        is_logo = filter_wm and in_corner and (pred.has_text < 0.15 or (pred.kind == "empty" and pred.has_text < 0.35 and not high_cjk_conf))
        is_low_dialogue_leak = (cy > height * 0.70) and in_center_x and pred.kind == "dialogue" and pred.kind_probability >= 0.72
        is_low_bar_noise = filter_wm and is_extreme_bottom and (pred.has_text < 0.15 or (pred.kind == "empty" and pred.has_text < 0.40 and not high_cjk_conf))
        sub.validation["judge_sign_check"] = {
            "kind": pred.kind,
            "kind_prob": round(pred.kind_probability, 3),
            "has_text": round(pred.has_text, 3),
            "is_low": cy > height * 0.70,
            "in_corner": in_corner,
        }
        if is_logo or is_low_dialogue_leak or is_low_bar_noise:
            rejected.add(id(sub))
    return [s for s in subs if id(s) not in rejected]


def _dedup_final_signs(subs: list[ExtractedSub], gap_tol: int) -> list[ExtractedSub]:
    ordered = sorted(subs, key=lambda s: (s.frame_start, -float(s.confidence or 0.0)))
    kept: list[ExtractedSub] = []
    for sub in ordered:
        c_key = fold("".join((sub.text or "").split()))
        c_chars = _cjk_chars(sub.text)
        c_bounds = rect([p for box in sub.boxes for p in box]) if sub.boxes else None
        merged = False
        for prev in reversed(kept):
            if sub.frame_start - prev.frame_end > gap_tol:
                continue
            p_key = fold("".join((prev.text or "").split()))
            if not c_key or not p_key:
                continue
            ov = overlap(c_bounds, rect([p for box in prev.boxes for p in box])) if (c_bounds and prev.boxes) else 1.0
            if ov < 0.25:
                continue
            sim = SequenceMatcher(None, c_key, p_key).ratio()
            same = c_key == p_key or c_key in p_key or p_key in c_key or sim >= 0.85
            if not same and ov >= 0.45 and sub.frame_start <= prev.frame_end + gap_tol:
                p_chars = _cjk_chars(prev.text)
                shared = len(c_chars & p_chars) / max(1, min(len(c_chars), len(p_chars))) if (c_chars and p_chars) else 0.0
                same = sim >= 0.62 or shared >= 0.60
            if not same:
                continue
            prev.frame_end = max(prev.frame_end, sub.frame_end)
            if (float(sub.confidence or 0), _cjk_count(sub.text)) > (float(prev.confidence or 0), _cjk_count(prev.text)):
                prev.text = prev.paddle_text = sub.text
                prev.confidence = sub.confidence
                prev.boxes = sub.boxes
                prev.best_frame = sub.best_frame
                prev.position = sub.position
                prev.validation.update({k: v for k, v in sub.validation.items() if k in ("sign_desc", "sign_align", "local_fast_sign")})
            merged = True
            break
        if not merged:
            kept.append(sub)
    return kept


def _clahe_boost(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def _is_cpu_execution(g_cfg: dict, pool) -> bool:
    if str(g_cfg.get("device", "")).lower() == "cpu":
        return True
    if str(g_cfg.get("ocr_onnx_device", "")).lower() == "cpu":
        return True
    if str(getattr(pool, "mode", "")).lower() == "cpu":
        return True
    status = getattr(pool, "status", None)
    if isinstance(status, dict) and str(status.get("device", "")).lower() == "cpu":
        return True
    return False


def _roi_margin_ok(
    bounds: tuple[float, float, float, float],
    roi: tuple[int, int, int, int],
    width: int,
    height: int,
    dlg_rects: list[tuple[int, int, int, int]],
    margin: int = 36,
) -> bool:
    bx0, by0, bx1, by1 = bounds
    rx0, ry0, rx1, ry1 = roi
    left_ok = (rx0 == 0) or (bx0 - rx0 >= margin)
    top_ok = (ry0 == 0) or (by0 - ry0 >= margin)
    right_ok = (rx1 >= width) or (rx1 - bx1 >= margin)
    bot_ok = (ry1 >= height) or (ry1 - by1 >= margin)
    if not bot_ok and dlg_rects:
        for _dx0, dy0, _dx1, _dy1 in dlg_rects:
            if abs(ry1 - dy0) <= 4:
                bot_ok = True
                break
    return left_ok and top_ok and right_ok and bot_ok


def scan_signs_fast(
    video_path: str,
    info,
    dialogue_zones: list,
    cfg,
    pool,
    progress=None,
    is_cancelled=None,
) -> list[ExtractedSub]:
    """Run fast local sign scanning without depending on Gemini."""
    signs_cfg = dict(cfg.signs if hasattr(cfg, "signs") else cfg.get("signs", {}))
    if signs_cfg.get("enabled") is False:
        return []
    g_cfg = cfg.globals if hasattr(cfg, "globals") else dict(cfg or {})
    lang = g_cfg.get("lang", "ch") or "ch"
    fps = info.fps or 25.0
    width, height = info.width, info.height

    spans = _resolve_scan_spans(info, dialogue_zones, cfg)
    if not spans:
        return []
    dlg_rects = _dialogue_exclusions(dialogue_zones, width, height)

    explicit_every = int(signs_cfg.get("scan_every_frames", 1) or 1)
    if explicit_every > 1:
        stride = explicit_every
    elif signs_cfg.get("fast_scan", True):
        stride = max(1, round(fps * float(signs_cfg.get("scan_interval_s", 0.45))))
    else:
        stride = 1

    perf = resolve_perf_profile(g_cfg)
    is_cpu = _is_cpu_execution(g_cfg, pool)
    batch_size = max(4, min(16, int(perf.get("det_batch_size", 16))))
    # On CPU, OnnxDetection defaults to batch=1: 1-frame batches immediately activate
    # ROI locking on active tracks starting from the 2nd frame of a sign.
    stage2_frame_batch = 1 if is_cpu else batch_size
    default_limit = 640 if perf.get("profile") == "laptop" else 800
    det_limit = int(signs_cfg.get("det_limit_side") or default_limit)
    gap_frames = max(stride * 2, int(signs_cfg.get("track_gap_frames", 2)))
    roi_thresh = float(signs_cfg.get("roi_heatmap_threshold", 0.20))
    uncovered_thresh = float(signs_cfg.get("roi_uncovered_threshold", 0.36))
    use_tight_rois = bool(signs_cfg.get("tight_roi_detection", True))
    roi_det_limit = min(det_limit, int(signs_cfg.get("roi_det_limit_side", 640)))

    tracker_cfg = dict(signs_cfg, scan_every_frames=stride, track_gap_frames=gap_frames)
    tracker = SignTracker(tracker_cfg)
    min_conf = float(signs_cfg.get("min_confidence", 0.75))
    chinese_only = bool(signs_cfg.get("chinese_only", True)) and str(lang or "ch").lower().startswith("ch")
    total_span_frames = sum(b - a + 1 for a, b in spans)
    rescue_cooldown = max(stride, round(fps * 2.0))
    rescue_state = {"count": 0, "last_frame": -rescue_cooldown}
    roi_cache = _SignRoiCache(max_bytes=int(signs_cfg.get("roi_cache_mb", 96)) * 1024 * 1024)
    stats_ref = signs_cfg.get("_stats_out") if isinstance(signs_cfg.get("_stats_out"), dict) else {}
    lock_stats = {"roi_locked_frames": 0, "roi_partial_frames": 0, "static_extended_frames": 0}

    def _filter_rows(raw_rows, conf_floor: float):
        out = []
        for box, (txt, sc) in raw_rows or []:
            t = (txt or "").strip()
            if not t or float(sc) < conf_floor:
                continue
            if _box_in_dialogue(rect(box), dlg_rects):
                continue
            if chinese_only and not _has_cjk(t):
                continue
            out.append((box, (t, float(sc))))
        return out

    def _rescue_stylized(src, hm: np.ndarray):
        rois = heatmap_rois(hm, width, height, dlg_rects)
        if not rois or not hasattr(pool, "batch_signs"):
            return []
        crops_r = []
        meta_r = []
        for rx0, ry0, rx1, ry1 in rois:
            raw_crop = _extract_bgr_box(src, rx0, ry0, rx1, ry1)
            if raw_crop is None or raw_crop.size == 0:
                continue
            raw_crop = _mask_dialogue_in_crop(raw_crop, rx0, ry0, dlg_rects)
            crop = _clahe_boost(raw_crop)
            up = cv2.resize(crop, None, fx=1.75, fy=1.75, interpolation=cv2.INTER_CUBIC)
            crops_r.append(up)
            meta_r.append((rx0, ry0, 1.75))
        if not crops_r:
            return []
        r_out = pool.batch_signs(lang, crops_r, limit_side=1280, box_thresh=0.30)
        found = []
        for (rx0, ry0, sc_f), rows in zip(meta_r, r_out):
            mapped = [([[p[0] / sc_f + rx0, p[1] / sc_f + ry0] for p in box], val) for box, val in (rows or [])]
            found.extend(_filter_rows(mapped, max(0.55, min_conf - 0.12)))
        return _dedup_roi_rows(found)

    def _update_track_locks(
        f_idx: int,
        src,
        filtered_rows: list,
        roi_rects: list[tuple[int, int, int, int, bool]] | None,
    ) -> None:
        """Update strict ROI lock signatures and native metadata on recently seen tracks."""
        if not filtered_rows or src is None:
            return
        # Associate filtered rows with tracks updated on this frame.
        for sub in tracker.subs:
            if sub.deleted or sub.frame_end != f_idx or not sub.boxes:
                continue
            sub.validation["_stage2_hits"] = int(sub.validation.get("_stage2_hits", 0)) + 1
            sub_b = rect([p for b in sub.boxes for p in b])
            # Store the exact rows belonging to this track so it can extend without OCR.
            sub_rows = [r for r in filtered_rows if overlap(rect(r[0]), sub_b) >= 0.25]
            if not sub_rows:
                sub_rows = [(b, (sub.text, float(sub.confidence or 0.9))) for b in sub.boxes]
            bx0 = max(0, int(sub_b[0]) - 6)
            by0 = max(0, int(sub_b[1]) - 6)
            bx1 = min(width, int(math.ceil(sub_b[2])) + 6)
            by1 = min(height, int(math.ceil(sub_b[3])) + 6)
            luma_crop = _extract_luma_box(src, bx0, by0, bx1, by1)
            sig = _roi_lock_signature(luma_crop)
            if sig is not None:
                sub.validation["_lock_sig"] = sig
                sub.validation["_lock_box"] = (bx0, by0, bx1, by1)
                sub.validation["_lock_rows"] = sub_rows
            if roi_rects:
                for rx0, ry0, rx1, ry1, is_native in roi_rects:
                    if is_native and rx0 <= sub_b[0] + 2 and ry0 <= sub_b[1] + 2 and rx1 >= sub_b[2] - 2 and ry1 >= sub_b[3] - 2:
                        sub.validation["_native_stage2_ok"] = True
                        if _roi_margin_ok(sub_b, (rx0, ry0, rx1, ry1), width, height, dlg_rects, margin=36):
                            sub.validation["_native_margin_ok"] = True
                        break

    def _match_active_locks(f_idx: int, src) -> tuple[list, list[tuple[float, float, float, float]]]:
        """Check whether active tracks remain visually intact (<0.05 ms/track)."""
        if src is None or not tracker.subs:
            return [], []
        carried_rows: list = []
        locked_boxes: list[tuple[float, float, float, float]] = []
        for sub in tracker.subs:
            if sub.deleted:
                continue
            dt = f_idx - sub.frame_end
            if dt <= 0 or dt > gap_frames:
                continue
            conf = float(sub.confidence or 0.0)
            hits = int(sub.validation.get("_stage2_hits", 0))
            lock_streak = int(sub.validation.get("_lock_streak", 0))
            # Re-verify with OCR every 24 locked frames (~10s) to guard against subtle edits.
            if lock_streak >= 24:
                continue
            # Require >=2 confirmations before locking so an incomplete fade-in is not frozen.
            if hits < 2 or conf < 0.82:
                continue
            lock_sig = sub.validation.get("_lock_sig")
            lock_box = sub.validation.get("_lock_box")
            lock_rows = sub.validation.get("_lock_rows")
            if lock_sig is None or lock_box is None or not lock_rows:
                continue
            bx0, by0, bx1, by1 = lock_box
            cur_luma = _extract_luma_box(src, bx0, by0, bx1, by1)
            cur_sig = _roi_lock_signature(cur_luma)
            if _roi_lock_matches(lock_sig, cur_sig):
                sub.validation["_lock_streak"] = lock_streak + 1
                carried_rows.extend(lock_rows)
                locked_boxes.append((float(bx0), float(by0), float(bx1), float(by1)))
        return carried_rows, locked_boxes

    def _select_stage2_rois(
        hm: np.ndarray | None,
        prob: float,
        eff_thresh: float,
        locked_boxes: list[tuple[float, float, float, float]],
    ) -> list[tuple[int, int, int, int]]:
        if hm is None or not use_tight_rois:
            return [(0, 0, width, height)]
        if locked_boxes:
            rois = uncovered_heatmap_rois(hm, locked_boxes, width, height, dlg_rects, thresh=uncovered_thresh)
            if not rois:
                return []
        else:
            if float(np.max(hm)) < 0.12 and prob >= eff_thresh:
                return [(0, 0, width, height)]
            rois = heatmap_rois(hm, width, height, dlg_rects, thresh=roi_thresh)
            if not rois:
                return [(0, 0, width, height)]
        # If ROIs cover nearly the whole frame (e.g. credits), use a single enclosing crop.
        total_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rois)
        if len(rois) > 1 and total_area > 0.72 * max(1, width * height):
            ux0 = min(r[0] for r in rois)
            uy0 = min(r[1] for r in rois)
            ux1 = max(r[2] for r in rois)
            uy1 = max(r[3] for r in rois)
            rois = [(ux0, uy0, ux1, uy1)]
        return rois

    def _run_stage2_batch(
        pending_items: list[tuple[int, object, float, np.ndarray | None, list[tuple[int, int, int, int]] | None, list]],
        lim: int,
        bthr: float | None,
    ):
        if not pending_items:
            return []
        flat_crops: list[np.ndarray] = []
        # Per-crop metadata: (item_pos, rx0, ry0)
        crop_meta: list[tuple[int, int, int]] = []
        item_rois: list[list[tuple[int, int, int, int, bool]]] = []

        for item_pos, (f_idx, src, _prob, _hm, rois, _carried) in enumerate(pending_items):
            actual_rois: list[tuple[int, int, int, int, bool]] = []
            if rois is None:
                bgr = src.full_bgr() if hasattr(src, "full_bgr") else src
                if bgr is not None and bgr.size > 0:
                    masked = _mask_dialogue_in_crop(bgr, 0, 0, dlg_rects)
                    flat_crops.append(masked)
                    crop_meta.append((item_pos, 0, 0))
                    is_nat = max(width, height) <= lim
                    actual_rois.append((0, 0, width, height, is_nat))
            else:
                for rx0, ry0, rx1, ry1 in rois:
                    raw_crop = _extract_bgr_box(src, rx0, ry0, rx1, ry1)
                    if raw_crop is None or raw_crop.size == 0:
                        continue
                    roi_cache.put(f_idx, rx0, ry0, rx1, ry1, raw_crop)
                    masked = _mask_dialogue_in_crop(raw_crop, rx0, ry0, dlg_rects)
                    ch, cw = masked.shape[:2]
                    is_nat = max(cw, ch) <= lim
                    flat_crops.append(masked)
                    crop_meta.append((item_pos, rx0, ry0))
                    actual_rois.append((rx0, ry0, rx1, ry1, is_nat))
            item_rois.append(actual_rois)

        if flat_crops:
            if hasattr(pool, "batch_signs"):
                batch_out = pool.batch_signs(lang, flat_crops, limit_side=lim, box_thresh=bthr)
            else:
                batch_out = pool.batch(lang, flat_crops)
        else:
            batch_out = []

        per_item_raw: list[list] = [[] for _ in pending_items]
        for (item_pos, rx0, ry0), raw_rows in zip(crop_meta, batch_out):
            if rx0 == 0 and ry0 == 0:
                per_item_raw[item_pos].extend(raw_rows or [])
            else:
                for box, val in raw_rows or []:
                    mapped = [[p[0] + rx0, p[1] + ry0] for p in box]
                    per_item_raw[item_pos].append((mapped, val))

        last = []
        for item_pos, (f_idx, src, prob, hm, _rois, carried_rows) in enumerate(pending_items):
            filtered = _dedup_roi_rows(_filter_rows(per_item_raw[item_pos], min_conf))
            if (
                not filtered
                and not carried_rows
                and hm is not None
                and prob >= 0.85
                and float(np.max(hm)) >= 0.60
                and rescue_state["count"] < 25
                and (f_idx - rescue_state["last_frame"]) >= rescue_cooldown
            ):
                rescue_state["count"] += 1
                rescue_state["last_frame"] = f_idx
                filtered = _rescue_stylized(src, hm)
            combined = _dedup_roi_rows(list(carried_rows) + filtered) if carried_rows else filtered
            tracker.process(f_idx, combined, [], image=src)
            if filtered:
                for sub in tracker.subs:
                    if not sub.deleted and sub.frame_end == f_idx:
                        sub.validation["_lock_streak"] = 0
                _update_track_locks(f_idx, src, combined, item_rois[item_pos])
            last = combined
        return last

    prev_cv_threads = None
    if is_cpu:
        try:
            prev_cv_threads = int(cv2.getNumThreads())
            cv2.setNumThreads(1)
        except Exception:
            prev_cv_threads = None

    cap: AvCapture | None = None
    try:
        used_gate = False
        if bool(signs_cfg.get("use_neural_gate", True)) and gate_available():
            try:
                gate = SignGatekeeper(g_cfg)
                eff_thresh = float(
                    gate.recommended_threshold
                    if signs_cfg.get("gate_threshold") is None
                    else signs_cfg.get("gate_threshold")
                )
                gate_bs = 16 if gate.provider == "CPUExecutionProvider" else 32
                pending: list[tuple[int, object, float, np.ndarray | None, list[tuple[int, int, int, int]] | None, list]] = []
                last_rows_gate: list = []

                for f_idx, view, prob, hm in stream_gated_frames_nonref(
                    video_path,
                    info,
                    spans,
                    stride,
                    gate,
                    batch_size=gate_bs,
                    gate_thresh=signs_cfg.get("gate_threshold"),
                    progress=progress,
                    is_cancelled=is_cancelled,
                    stats_out=stats_ref,
                    dlg_rects=dlg_rects,
                    return_views=True,
                    skip_static=True,
                ):
                    if view is None:
                        # Static scene skipped before the gate: extend active tracks without OCR.
                        if pending:
                            last_rows_gate = _run_stage2_batch(pending, roi_det_limit, 0.45)
                            pending.clear()
                        if last_rows_gate:
                            tracker.process(f_idx, last_rows_gate, [], image=None)
                            lock_stats["static_extended_frames"] += 1
                        continue

                    # Check visual lock on active tracks before launching DBNet/CTC.
                    carried_rows, locked_boxes = _match_active_locks(f_idx, view)
                    if locked_boxes:
                        rois = _select_stage2_rois(hm, prob, eff_thresh, locked_boxes)
                        if not rois:
                            # All heatmap peaks are covered by locked tracks.
                            if pending:
                                last_rows_gate = _run_stage2_batch(pending, roi_det_limit, 0.45)
                                pending.clear()
                            tracker.process(f_idx, carried_rows, [], image=view)
                            last_rows_gate = carried_rows
                            lock_stats["roi_locked_frames"] += 1
                            continue
                        lock_stats["roi_partial_frames"] += 1
                    else:
                        rois = _select_stage2_rois(hm, prob, eff_thresh, [])

                    pending.append((f_idx, view, prob, hm, rois, carried_rows))
                    if len(pending) >= stage2_frame_batch:
                        last_rows_gate = _run_stage2_batch(pending, roi_det_limit, 0.45)
                        pending.clear()
                if pending:
                    _run_stage2_batch(pending, roi_det_limit, 0.45)
                    pending.clear()
                used_gate = True
            except Exception:
                used_gate = False
                tracker = SignTracker(tracker_cfg)
                roi_cache.clear()

        if not used_gate:
            sample_indices = [f for a, b in spans for f in range(a, b + 1, stride)]
            total_samples = len(sample_indices)
            cap = AvCapture(video_path, is_cancelled)
            prev_thumb = None
            last_rows: list = []
            pending_fb: list[tuple[int, object, float, np.ndarray | None, list[tuple[int, int, int, int]] | None, list]] = []
            done = 0
            for f_idx in sample_indices:
                if is_cancelled and is_cancelled():
                    raise ExtractionCancelled()
                cap.set(1, f_idx)
                if hasattr(cap, "read_view"):
                    ok, view = cap.read_view()
                    if not ok or view is None:
                        done += 1
                        continue
                    thumb = _luma_thumb(view, dlg_rects, width, height)
                    if _scene_static(prev_thumb, thumb) and not pending_fb:
                        tracker.process(f_idx, last_rows, [], image=None)
                        done += 1
                        if progress is not None and (done % 10 == 0 or done == total_samples):
                            progress("signs", done, total_samples, f"Local signs ({len(tracker.subs)})")
                        continue
                    prev_thumb = thumb
                    src = view
                else:
                    ok, src = cap.read()
                    if not ok or src is None:
                        done += 1
                        continue

                pending_fb.append((f_idx, src, 0.0, None, None, []))
                done += 1
                if len(pending_fb) >= batch_size:
                    last_rows = _run_stage2_batch(pending_fb, det_limit, None)
                    pending_fb.clear()
                    if progress is not None:
                        progress("signs", done, total_samples, f"Local signs ({len(tracker.subs)})")
            if pending_fb:
                _run_stage2_batch(pending_fb, det_limit, None)

        if stats_ref is not None:
            stats_ref.update(lock_stats)

        if progress is not None:
            progress("signs", 1, 1, f"Refining {len(tracker.subs)} signs…")

        filtered_subs = filter_sign_tracks(tracker.subs, width, height, fps, total_span_frames, lang, signs_cfg)
        if not filtered_subs:
            return []

        if cap is None:
            cap = AvCapture(video_path, is_cancelled)
        refined_subs = refine_sign_boundaries_fast(
            cap,
            filtered_subs,
            stride,
            fps,
            spans[0][0],
            spans[-1][1],
            signs_cfg,
            is_cancelled=is_cancelled,
        )
        # Merge overlapping duplicate tracks BEFORE native re-OCR to avoid reading the same sign twice.
        refined_subs = _dedup_final_signs(refined_subs, gap_frames)
        re_ocr_signs_native(
            cap,
            refined_subs,
            dlg_rects,
            lang,
            pool,
            width,
            height,
            signs_cfg,
            is_cancelled=is_cancelled,
            roi_cache=roi_cache,
            stride=stride,
        )
        refined_subs = filter_sign_tracks(refined_subs, width, height, fps, total_span_frames, lang, signs_cfg)
        refined_subs = _judge_sign_tracks_with_vision(
            cap, refined_subs, width, height, signs_cfg, roi_cache=roi_cache
        )
        final_subs = _dedup_final_signs(refined_subs, gap_frames)
        if stats_ref is not None:
            stats_ref["roi_cache_hits"] = roi_cache.hits
            stats_ref["roi_cache_misses"] = roi_cache.misses
        for sub in final_subs:
            for k in [k for k in sub.validation if k.startswith("_")]:
                sub.validation.pop(k, None)
            sub.validation["local_fast_sign"] = True
            if sub.boxes and "sign_align" not in sub.validation:
                sub.validation["sign_align"] = _sign_alignment(rect([p for box in sub.boxes for p in box]), width, height)
            if info.timeline:
                info.timeline.apply(sub)
        return final_subs
    finally:
        roi_cache.clear()
        if cap is not None:
            cap.release()
        if prev_cv_threads is not None:
            try:
                cv2.setNumThreads(prev_cv_threads)
            except Exception:
                pass


def ensure_signs_for_result(
    video_path: str,
    result,
    preset,
    cfg,
    progress=None,
    is_cancelled=None,
) -> None:
    """Run local sign scanning if enabled and not already executed by the main extraction (e.g., fast engine)."""
    signs_cfg = cfg.signs if hasattr(cfg, "signs") else {}
    if not signs_cfg.get("enabled") or not signs_cfg.get("fast_scan", True):
        return
    if SIGN_ZONE in result.by_zone:
        return
    from qiroocr.extraction import pipeline as _pipe
    from qiroocr.models import ZoneReport

    settings = dict(cfg.globals, signs=dict(signs_cfg))
    pool = _pipe.create_ocr_pool(settings, is_cancelled=is_cancelled)
    try:
        signs = scan_signs_fast(
            video_path,
            result.info,
            preset.enabled_zones(),
            cfg,
            pool,
            progress=progress,
            is_cancelled=is_cancelled,
        )
    finally:
        if hasattr(pool, "close"):
            pool.close()
    result.by_zone[SIGN_ZONE] = signs
    if signs and not any(r.zone_id == SIGN_ZONE for r in result.reports):
        sz = sign_zone(result.info.width, result.info.height)
        limit = float(cfg.lens.get("trigger_below_conf", 85))
        low = sum(1 for s in signs if not s.deleted and s.confidence * 100 < limit)
        result.reports.append(ZoneReport(zone_id=sz.id, zone_name=sz.name, subs=len(signs), low_conf=low))

