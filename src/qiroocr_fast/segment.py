"""Cheap temporal segmentation: detect where outlined white text changes in the zone.

Performs no OCR: only proposes frame-level start/end candidates. The decision model
determines whether text is present and whether two candidates are the same subtitle;
Google Lens reads them.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Segment:
    start: int                 # First frame index.
    end: int                   # Last frame index, inclusive.
    t_start: float             # PTS of the first frame (s).
    t_end: float               # PTS of the frame after the last (s).
    peak: int = 0              # Maximum mask pixel count.
    best: int = 0              # Representative frame.
    bbox: tuple = (0, 0, 0, 0) # Text box in zone coordinates (x0, y0, x1, y1).
    crops: dict = field(default_factory=dict)  # Frame index -> BGR zone crop.
    has_text: float = 1.0
    text: str = ""
    lens_texts: list = field(default_factory=list)
    notes: list = field(default_factory=list)


_TEXT_KERNEL = np.ones((5, 5), np.uint8)


def text_mask(gray: np.ndarray, bright=192, dark=84, k=5) -> np.ndarray:
    """Detect pixels belonging to dark-outlined or locally contrasted text in uint8 SIMD."""
    if gray.size == 0 or int(gray.max()) <= 148:
        return np.zeros(gray.shape, dtype=bool)
    kernel = _TEXT_KERNEL if k == 5 else np.ones((k, k), np.uint8)
    eroded = cv2.erode(gray, kernel)
    # dilate(eroded < T, k) equals erode(eroded, k) < T: avoids uint8 allocs and 2 dilates.
    double_eroded = cv2.erode(eroded, kernel)
    lit = (gray > bright) & (double_eroded < dark)
    cand_high = gray > 148
    if cand_high.any():
        cand = cand_high & (cv2.subtract(gray, cv2.blur(gray, (9, 9))) > 32)
        if cand.any():
            return lit | (cand & (double_eroded < 128))
    return lit


_LIMITED = np.clip((np.arange(256) - 16) * 255.0 / 219.0 + 0.5, 0, 255).astype(np.uint8)
_LIMITED_LUT = _LIMITED.reshape(256, 1)


def luma(frame, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Read zone grayscale from the frame Y plane (vectorized LUT/convertScaleAbs)."""
    name = frame.format.name
    p = frame.planes[0]
    if name in ("yuv420p10le", "yuv422p10le", "yuv444p10le"):
        a = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[y:y + h, x:x + w]
        return cv2.convertScaleAbs(a, alpha=(255.0 / 219.0) * 0.25, beta=-16.0 * (255.0 / 219.0))
    if name == "p010le":
        a = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[y:y + h, x:x + w]
        return cv2.convertScaleAbs(a, alpha=(255.0 / 219.0) / 256.0, beta=-16.0 * (255.0 / 219.0))
    if name in ("yuv420p", "yuv422p", "yuv444p", "nv12", "nv21"):
        a = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[y:y + h, x:x + w]
        return cv2.LUT(a, _LIMITED_LUT)
    if name in ("yuvj420p", "yuvj422p", "yuvj444p"):
        return np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[y:y + h, x:x + w]
    return frame.to_ndarray(format="gray")[y:y + h, x:x + w]


def _snapshot_yuv(frame, x: int, y: int, w: int, h: int):
    """Lightweight zone capture (YUV slice without cvtColor) to materialize cur.end only when closing."""
    name = frame.format.name
    if name in ("yuv420p", "yuv420p10le"):
        x0, y0 = x & ~1, y & ~3
        x1 = min(frame.width & ~1, (x + w + 1) & ~1)
        y1 = min(frame.height & ~1, (y + h + 1) & ~1)
        is10 = name.endswith("10le")
        planes = []
        for i, (a, b, c, d) in enumerate(((y0, y1, x0, x1), (y0 // 2, y1 // 2, x0 // 2, x1 // 2), (y0 // 2, y1 // 2, x0 // 2, x1 // 2))):
            p = frame.planes[i]
            if is10:
                arr = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[a:b, c:d].copy()
            else:
                arr = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[a:b, c:d].copy()
            planes.append(arr)
        return ("yuv", is10, x - x0, y - y0, w, h, x1 - x0, planes)
    return ("bgr", zone_bgr(frame, x, y, w, h))


def _materialize_snapshot(snap) -> np.ndarray:
    """Convert a lightweight YUV/BGR capture into a BGR24 crop of the zone."""
    if snap[0] == "bgr":
        return snap[1]
    _, is10, ox, oy, w, h, W, planes = snap
    if is10:
        planes = [(p >> 2).astype(np.uint8) for p in planes]
    if planes[1].shape[0] % 2 != 0:
        planes[0] = np.vstack([planes[0], planes[0][-1:], planes[0][-1:]])
        planes[1] = np.vstack([planes[1], planes[1][-1:]])
        planes[2] = np.vstack([planes[2], planes[2][-1:]])
    yuv = np.concatenate([planes[0], np.ascontiguousarray(planes[1]).reshape(-1, W), np.ascontiguousarray(planes[2]).reshape(-1, W)])
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    return bgr[oy:oy + h, ox:ox + w].copy()


def _decode_frames(container, stream, hw_ctx=None):
    """Iterate decoded frames from NVDEC/CUVID (``hw_ctx``) or PyAV CPU decoder."""
    if hw_ctx is None:
        yield from container.decode(stream)
        return
    for pkt in container.demux(stream):
        yield from hw_ctx.decode(pkt)
    yield from hw_ctx.decode(None)


def zone_bgr(frame, x: int, y: int, w: int, h: int) -> np.ndarray:
    """BGR crop of a zone, converting only that region (supports NV12/P010LE from CUVID)."""
    name = frame.format.name
    if name in ("nv12", "p010le"):
        from qiroocr.extraction.timeline import frame_bgr
        return frame_bgr(frame, x, y, x + w, y + h)
    if name in ("yuv420p", "yuv420p10le"):
        x0, y0 = x & ~1, y & ~3
        x1 = min(frame.width & ~1, (x + w + 1) & ~1)
        y1 = min(frame.height & ~1, (y + h + 1) & ~1)
        planes = []
        for i, (a, b, c, d) in enumerate(((y0, y1, x0, x1), (y0 // 2, y1 // 2, x0 // 2, x1 // 2), (y0 // 2, y1 // 2, x0 // 2, x1 // 2))):
            p = frame.planes[i]
            if name.endswith("10le"):
                arr = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[a:b, c:d]
                arr = (arr >> 2).astype(np.uint8)
            else:
                arr = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[a:b, c:d]
            planes.append(arr)
        # For heights like 818, y1-y0 may not be a multiple of 4 (odd U/V rows): pad to a multiple of 4.
        ch = planes[1].shape[0]
        if ch % 2 != 0:
            planes[0] = np.vstack([planes[0], planes[0][-1:], planes[0][-1:]])
            planes[1] = np.vstack([planes[1], planes[1][-1:]])
            planes[2] = np.vstack([planes[2], planes[2][-1:]])
        W = x1 - x0
        yuv = np.concatenate([planes[0], np.ascontiguousarray(planes[1]).reshape(-1, W), np.ascontiguousarray(planes[2]).reshape(-1, W)])
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        return bgr[y - y0:y - y0 + h, x - x0:x - x0 + w].copy()
    return frame.to_ndarray(format="bgr24")[y:y + h, x:x + w].copy()


def small_mask(m: np.ndarray) -> np.ndarray:
    """Quarter-scale mask used by segmentation to measure changes."""
    h, w = m.shape
    return cv2.resize(m.view(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA) > 0


def scan(video: str, rect, t0: float = 0.0, t1: float | None = None, *,
         min_pixels=6, change=0.55, min_frames=2, progress=None, is_cancelled=None, threads=None):
    """Scan all frames on the exact PTS grid (without skipping B-frames).

    Requests only the luma plane from PyAV; BGR is generated only for the few keyframes per
    segment. Returns (segments, fps, total_frames, activity, exact_times, masks).
    """
    import av
    from qiroocr.extraction.timeline import load_timeline, open_hw_decoder

    x, y, w, h = rect
    tl_times = None
    tl_fps = None
    tl_origin = 0
    try:
        tl = load_timeline(video, is_cancelled=is_cancelled)
        if tl is not None and len(tl.times) > 0:
            arr_t = np.asarray(tl.times, dtype=np.float64)
            lo = int(np.searchsorted(arr_t, float(t0) - 1e-6))
            hi = int(np.searchsorted(arr_t, float(t1) - 1e-6)) if t1 is not None else len(arr_t)
            if hi > lo:
                tl_times = arr_t[lo:hi]
                tl_origin = int(getattr(tl, "origin_pts", 0) or 0)
                if getattr(tl, "fps_num", 0) and getattr(tl, "fps_den", 0):
                    tl_fps = float(tl.fps_num) / float(tl.fps_den)
                else:
                    tl_fps = float(getattr(tl, "fps", 0) or 25.0)
    except Exception:
        tl_times = None

    container = av.open(video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    try:
        stream.codec_context.skip_loop_filter = "ALL"
    except Exception:
        pass
    if threads:
        cv2.setNumThreads(1)
        stream.thread_count = int(threads)
    else:
        stream.thread_count = min(16, max(4, (os.cpu_count() or 4) // 2))
    fps = tl_fps or float(stream.average_rate or 25)
    duration = float(container.duration / 1e6) if container.duration else None
    t1 = t1 if t1 is not None else duration
    hw_ctx = open_hw_decoder(stream)
    if t0 > 1:
        tb = float(stream.time_base)
        seek_pts = tl_origin + int(max(0.0, t0 - 2.0) / tb)
        container.seek(seek_pts, stream=stream, backward=True)
        if hw_ctx is not None:
            hw_ctx.flush_buffers()

    dil = np.ones((3, 3), np.uint8)
    segments: list[Segment] = []
    cur = None
    prev = prev_d = None
    last_report = 0.0
    gw = max(1, w // 4)
    gh = max(1, h // 4)
    row_bytes = (gw * gh + 7) // 8
    cx_a, cx_b = gw // 7, max(gw // 7 + 1, gw - gw // 7)

    use_grid = tl_times is not None and len(tl_times) > 0
    if use_grid:
        n_total = len(tl_times)
        act_arr = np.zeros(n_total, dtype=np.int32)
        mask_arr = np.zeros((n_total, row_bytes), dtype=np.uint8)
    else:
        times_list: list[float] = []
        act_list: list[int] = []
        mask_list: list[np.ndarray] = []

    idx = 0
    prev_idx = -1
    tb_f = float(stream.time_base)
    last_snap = None
    last_snap_info = (-1, 0)
    def _flush_cur_tail(seg_obj) -> None:
        s_idx, s_n = last_snap_info
        if last_snap is not None and s_idx == seg_obj.end and s_idx not in seg_obj.crops:
            seg_obj.crops[s_idx] = (_materialize_snapshot(last_snap), s_n)

    try:
        for frame in _decode_frames(container, stream, hw_ctx):
            if use_grid and frame.pts is not None:
                t = float((frame.pts - tl_origin) * tb_f)
            else:
                t = float(frame.time)
            if t < t0 - 1e-6:
                continue
            if t1 is not None and t >= t1 - 1e-6:
                break
            if is_cancelled and is_cancelled():
                raise KeyboardInterrupt

            if use_grid:
                idx = min(n_total - 1, max(0, int(np.searchsorted(tl_times, t - 1e-4))))
                if prev_idx >= 0 and idx <= prev_idx:
                    continue

            gray = luma(frame, x, y, w, h)
            m = text_mask(gray)
            small = small_mask(m)
            packed = np.packbits(small)
            n = int(small.sum())
            on = n >= min_pixels
            d = 1.0
            sd = small if n == 0 else cv2.dilate(small.view(np.uint8), dil).astype(bool)
            if prev is not None:
                pn = int(prev.sum())
                ret_p = float((prev & sd).sum() / max(pn, 1))
                ret_c = float((small & prev_d).sum() / max(n, 1))
                d_full = 1.0 - min(ret_p, ret_c)
                d = d_full
                if small.shape[1] >= 16:
                    c_now = small[:, cx_a:cx_b]
                    c_prev = prev[:, cx_a:cx_b]
                    cn, cpn = int(c_now.sum()), int(c_prev.sum())
                    if cn >= 12 and cpn >= 12:
                        rc_p = float((c_prev & sd[:, cx_a:cx_b]).sum() / cpn)
                        rc_c = float((c_now & prev_d[:, cx_a:cx_b]).sum() / cn)
                        d_center = 1.0 - min(rc_p, rc_c)
                        if d_center > d:
                            d = d_center

            if use_grid:
                act_arr[idx] = n
                mask_arr[idx] = packed
                if cur is not None and (not on or d > change):
                    _flush_cur_tail(cur)
                    if prev_idx > cur.end:
                        act_arr[cur.end + 1:prev_idx + 1] = act_arr[cur.end]
                        mask_arr[cur.end + 1:prev_idx + 1] = mask_arr[cur.end]
                        cur.end = prev_idx
                    segments.append(cur)
                    cur = None
                if on and cur is None:
                    cur = Segment(idx, idx, float(tl_times[idx]), float(tl_times[idx]))
                elif cur is not None:
                    if idx > prev_idx >= cur.start:
                        act_arr[prev_idx + 1:idx] = n
                        mask_arr[prev_idx + 1:idx] = packed
                    cur.end = idx
                prev_idx = idx
            else:
                times_list.append(t)
                act_list.append(n)
                mask_list.append(packed)
                if cur is not None and (not on or d > change):
                    _flush_cur_tail(cur)
                    segments.append(cur)
                    cur = None
                if on and cur is None:
                    cur = Segment(idx, idx, t, t)
                if cur is not None:
                    cur.end = idx
                idx += 1

            if cur is not None:
                prev_peak = cur.peak
                if n >= cur.peak:
                    cur.peak = n
                pos_idx = idx if use_grid else (idx - 1)
                if not cur.crops or (pos_idx - max(cur.crops)) >= 4 or n > int(1.12 * prev_peak):
                    cur.crops[pos_idx] = (zone_bgr(frame, x, y, w, h), n)
                    if len(cur.crops) > 40:
                        keep = sorted(cur.crops)[::2]
                        cur.crops = {k: cur.crops[k] for k in keep}
                else:
                    last_snap = _snapshot_yuv(frame, x, y, w, h)
                    last_snap_info = (pos_idx, n)
            prev, prev_d = small, sd
            if progress and t - last_report >= 5:
                last_report = t
                progress(t, t1)
        if cur is not None:
            _flush_cur_tail(cur)
            segments.append(cur)
    finally:
        hw_ctx = None
        container.close()

    times_out = tl_times if use_grid else np.array(times_list)
    act_out = act_arr if use_grid else np.array(act_list, np.int32)
    mask_out = mask_arr if use_grid else (np.stack(mask_list) if mask_list else np.zeros((0, 1), np.uint8))
    n_out = len(times_out)
    out = []
    for s in segments:
        span = s.end - s.start + 1
        if span < min_frames and not (use_grid and s.peak >= min_pixels):
            continue
        s.t_start = float(times_out[s.start])
        s.t_end = float(times_out[s.end + 1]) if s.end + 1 < n_out else float(times_out[s.end]) + 1.0 / fps
        _finish(s)
        out.append(s)
    return out, fps, n_out, act_out, times_out, mask_out


def _scan_chunk(video, rect, ta, tb, kw):
    return scan(video, rect, ta, tb, **kw)


def scan_parallel(video: str, rect, t0: float = 0.0, t1: float | None = None, *, workers: int = 6,
                  min_frames=2, **kw):
    """Run ``scan`` split across time chunks, one per process (decoding and masking are
    CPU-bound and scale nearly linearly). Segments split across a seam are stitched back together."""
    import av
    from qiroocr.extraction.timeline import load_timeline, open_hw_decoder

    c = av.open(video)
    s = c.streams.video[0]
    fps = float(s.average_rate or 25)
    dur = float(c.duration / 1e6) if c.duration else None
    hw_probe = open_hw_decoder(s)
    if hw_probe is not None:
        hw_probe = None
        workers = min(workers, 2)
    c.close()

    tl_arr = None
    try:
        tl = load_timeline(video)
        if tl is not None and len(tl.times) > 0:
            tl_arr = np.asarray(tl.times, dtype=np.float64)
            if getattr(tl, "fps_num", 0) and getattr(tl, "fps_den", 0):
                fps = float(tl.fps_num) / float(tl.fps_den)
    except Exception:
        tl_arr = None

    t1 = t1 if t1 is not None else (float(tl_arr[-1]) + 1.0 / fps if tl_arr is not None and len(tl_arr) else dur)
    kw.pop("progress", None)
    kw.pop("is_cancelled", None)
    if workers <= 1 or not t1 or t1 - t0 < 20:
        return scan(video, rect, t0, t1, min_frames=min_frames, **kw)

    if tl_arr is not None and len(tl_arr) > 0:
        lo = int(np.searchsorted(tl_arr, float(t0) - 1e-6))
        hi = int(np.searchsorted(tl_arr, float(t1) - 1e-6))
        if hi - lo >= workers * 4:
            cuts = [float(t0)]
            for k in range(1, workers):
                ci = lo + ((hi - lo) * k) // workers
                cuts.append(0.5 * (float(tl_arr[ci - 1]) + float(tl_arr[ci])))
            cuts.append(float(t1))
        else:
            snap = lambda t: (round(t * fps) - 0.5) / fps
            cuts = [t0] + [snap(t0 + (t1 - t0) * k / workers) for k in range(1, workers)] + [t1]
    else:
        # Place chunk seams mid-frame so no frame falls into two chunks.
        snap = lambda t: (round(t * fps) - 0.5) / fps
        cuts = [t0] + [snap(t0 + (t1 - t0) * k / workers) for k in range(1, workers)] + [t1]

    min_px = int(kw.get("min_pixels", 6))
    kw = {**kw, "min_frames": 1, "threads": max(1, (os.cpu_count() or 8) // workers)}
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            futs = [pool.submit(_scan_chunk, video, rect, a, b, kw) for a, b in zip(cuts, cuts[1:])]
            parts = [f.result() for f in futs]
    except Exception:                       # e.g., main process cannot be reimported: single process
        kw1 = {k: v for k, v in kw.items() if k not in ("threads", "min_frames")}
        return scan(video, rect, t0, t1, min_frames=min_frames, **kw1)
    segs: list[Segment] = []
    acts, times, masks = [], [], []
    offset = 0
    for part_segs, _fps, n, act, tm, mk in parts:
        for sg in part_segs:
            sg.start += offset
            sg.end += offset
            sg.best += offset
            sg.crops = {k + offset: v for k, v in sg.crops.items()}
            if segs and sg.start == segs[-1].end + 1 and offset and sg.start == offset and segs[-1].end == offset - 1:
                p = segs[-1]                        # Text continues across both sides of the seam.
                big = sg if (sg.end - sg.start) > (p.end - p.start) else p
                p.end, p.t_end = sg.end, sg.t_end
                p.peak = max(p.peak, sg.peak)
                p.best, p.bbox, p.crops = big.best, big.bbox, big.crops
                continue
            segs.append(sg)
        acts.append(act)
        times.append(tm)
        masks.append(mk)
        offset += n
    segs = [sg for sg in segs if (sg.end - sg.start + 1) >= min_frames or sg.peak >= min_px]
    return (segs, fps, offset, np.concatenate(acts), np.concatenate(times),
            np.concatenate([m for m in masks if len(m)]) if any(len(m) for m in masks) else np.zeros((0, 1), np.uint8))


SCAN_VERSION = 9


def cached_scan(video: str, rect, t0=0.0, t1=None, cache_dir=None, **kw):
    """``scan`` with disk cache (PNG crops): comparing engines skips repeated decoding."""
    import hashlib
    import os
    import pickle
    from pathlib import Path
    st = os.stat(video)
    key = hashlib.sha256(repr((SCAN_VERSION, os.path.abspath(video), st.st_size, int(st.st_mtime),
                               tuple(int(v) for v in rect), round(t0, 3), t1 and round(t1, 3),
                               sorted((k, v) for k, v in kw.items() if k not in ("progress", "is_cancelled", "workers")))
                              ).encode()).hexdigest()[:24]
    path = Path(cache_dir) / f"{key}.pkl" if cache_dir else None
    if path and path.exists():
        with path.open("rb") as f:
            data = pickle.load(f)
        for s in data[0]:
            s.crops = {k: cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR) for k, v in s.crops.items()}
        return (*data, True)
    segs, fps, n, act, times, masks = scan_parallel(video, rect, t0, t1, **kw)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        packed = []
        for s in segs:
            c = Segment(**{**s.__dict__, "crops": {k: cv2.imencode(".png", v)[1].tobytes() for k, v in s.crops.items()},
                           "lens_texts": [], "notes": []})
            packed.append(c)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("wb") as f:
                pickle.dump((packed, fps, n, act, times, masks), f, protocol=4)
            tmp.replace(path)
        except OSError:
            pass
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return segs, fps, n, act, times, masks, False


def grab_frames(video: str, rect, times, wanted: list[float]):
    """Zone crops for frames with PTS in ``wanted`` (sorted), in a single seek."""
    import av
    from qiroocr.extraction.timeline import load_timeline, open_hw_decoder

    x, y, w, h = rect
    out = {}
    if not wanted:
        return out
    tl_origin = 0
    try:
        tl = load_timeline(video)
        if tl is not None:
            tl_origin = int(getattr(tl, "origin_pts", 0) or 0)
    except Exception:
        tl_origin = 0

    c = av.open(video)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    tb = float(s.time_base)
    try:
        c.seek(tl_origin + int(max(0.0, wanted[0] - 1.5) / tb), stream=s, backward=True)
        need = sorted(set(float(t) for t in wanted))
        tol = 0.015
        j = 0
        for f in c.decode(s):
            t = float((f.pts - tl_origin) * tb) if f.pts is not None else float(f.time)
            while j < len(need) and need[j] < t - tol:
                j += 1
            if j < len(need) and abs(need[j] - t) <= tol:
                out[round(need[j], 4)] = zone_bgr(f, x, y, w, h)
                j += 1
            if j >= len(need) or t > need[-1] + tol:
                break
    finally:
        c.close()
    return out


class IndexedFrameGrabber:
    """Reusable BGR crop reader by frame index with RoiCache and GOP preload support."""

    def __init__(
        self,
        video: str,
        rect,
        times,
        max_gap_frames: int = 120,
        roi_cache=None,
        zone_key: str = "0",
        preload_indices: set[int] | None = None,
    ) -> None:
        self.video = video
        self.rect = tuple(int(v) for v in rect)
        self.times_arr = np.asarray(times, dtype=np.float64)
        self.max_gap_frames = max_gap_frames
        self.roi_cache = roi_cache
        self.zone_key = str(zone_key)
        self._preload: set[int] = set(int(i) for i in preload_indices) if preload_indices else set()
        self._container = None
        self._stream = None
        self._hw_ctx = None
        self._tb = 0.0
        self._origin = 0
        self._cache: dict[int, np.ndarray] = {}

    def _ensure_open(self) -> None:
        if self._container is not None:
            return
        import av
        from qiroocr.extraction.timeline import load_timeline, open_hw_decoder
        try:
            tl = load_timeline(self.video)
            if tl is not None:
                self._origin = int(getattr(tl, "origin_pts", 0) or 0)
        except Exception:
            self._origin = 0
        self._container = av.open(self.video)
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self._hw_ctx = open_hw_decoder(self._stream)
        self._tb = float(self._stream.time_base)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._hw_ctx = None
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None

    def get_many(
        self,
        wanted_indices: list[int],
        preload_indices: set[int] | None = None,
    ) -> dict[int, np.ndarray]:
        if len(self.times_arr) == 0 or not wanted_indices:
            return {}
        if preload_indices:
            self._preload.update(int(i) for i in preload_indices)
        n_times = len(self.times_arr)
        if self.roi_cache is not None:
            for i in wanted_indices:
                ii = int(i)
                if 0 <= ii < n_times and ii not in self._cache:
                    hit = self.roi_cache.get(self.zone_key, ii)
                    if hit is not None:
                        self._cache[ii] = hit

        x, y, w, h = self.rect
        missing = sorted({int(i) for i in wanted_indices if 0 <= int(i) < n_times and int(i) not in self._cache})
        if missing:
            self._ensure_open()
            clusters: list[list[int]] = []
            for idx in missing:
                if clusters and (idx - clusters[-1][-1]) <= self.max_gap_frames:
                    clusters[-1].append(idx)
                else:
                    clusters.append([idx])
            c, s, tb, origin = self._container, self._stream, self._tb, self._origin
            times_arr = self.times_arr
            pre = self._preload
            for cl in clusters:
                t_start = float(times_arr[cl[0]])
                t_end = float(times_arr[cl[-1]])
                need = set(cl)
                if pre:
                    lo_pre = max(0, cl[0] - 24)
                    hi_pre = min(n_times - 1, cl[-1] + 24)
                    extra_pre = [
                        k for k in range(lo_pre, hi_pre + 1)
                        if k in pre and k not in self._cache and k not in need
                    ]
                    if self.roi_cache is not None and extra_pre:
                        still_pre = []
                        for k in extra_pre:
                            hit = self.roi_cache.get(self.zone_key, k)
                            if hit is not None:
                                self._cache[k] = hit
                            else:
                                still_pre.append(k)
                        extra_pre = still_pre
                else:
                    extra_pre = []
                t_seek = float(times_arr[min(cl[0], extra_pre[0])]) if extra_pre else t_start
                t_lim = float(times_arr[max(cl[-1], extra_pre[-1])]) if extra_pre else t_end
                pre_set = need | set(extra_pre)
                c.seek(origin + int(max(0.0, t_seek - 0.8) / tb), stream=s, backward=True, any_frame=False)
                if self._hw_ctx is not None:
                    self._hw_ctx.flush_buffers()
                got = 0
                got_pre = 0
                for f in _decode_frames(c, s, self._hw_ctx):
                    ft = float((f.pts - origin) * tb) if f.pts is not None else float(f.time)
                    if ft < t_seek - 0.08:
                        continue
                    idx = min(n_times - 1, max(0, int(np.searchsorted(times_arr, ft - 1e-4))))
                    if idx + 1 < n_times and abs(float(times_arr[idx + 1]) - ft) < abs(float(times_arr[idx]) - ft):
                        idx += 1
                    if idx in pre_set and idx not in self._cache:
                        crop = zone_bgr(f, x, y, w, h)
                        self._cache[idx] = crop
                        if self.roi_cache is not None:
                            self.roi_cache.put(self.zone_key, idx, crop)
                        if idx in need:
                            got += 1
                        got_pre += 1
                    if got_pre >= len(pre_set) or ft > t_lim + 0.04:
                        break
        return {int(i): self._cache[int(i)] for i in wanted_indices if int(i) in self._cache}


def grab_frame_indices(
    video: str,
    rect,
    times,
    wanted_indices: list[int],
    max_gap_frames: int = 120,
    roi_cache=None,
    zone_key: str = "0",
    preload_indices: set[int] | None = None,
) -> dict[int, np.ndarray]:
    """Read zone BGR crops for indices in ``times``, reusing RoiCache if available."""
    if not wanted_indices or len(times) == 0:
        return {}
    with IndexedFrameGrabber(
        video, rect, times, max_gap_frames=max_gap_frames,
        roi_cache=roi_cache, zone_key=zone_key, preload_indices=preload_indices,
    ) as g:
        return g.get_many(wanted_indices)


def grab_luma_windows(video: str, rect, times, wanted_indices: list[int], max_gap_frames: int = 60) -> dict[int, np.ndarray]:
    """Read only the luma plane (without BGR) for indices grouped by nearby windows."""
    import av
    from qiroocr.extraction.timeline import load_timeline

    if not wanted_indices or len(times) == 0:
        return {}
    x, y, w, h = rect
    ordered = sorted({idx for idx in wanted_indices if 0 <= idx < len(times)})
    if not ordered:
        return {}
    clusters: list[list[int]] = []
    for idx in ordered:
        if clusters and (idx - clusters[-1][-1]) <= max_gap_frames:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    tl_origin = 0
    try:
        tl = load_timeline(video)
        if tl is not None:
            tl_origin = int(getattr(tl, "origin_pts", 0) or 0)
    except Exception:
        tl_origin = 0

    out: dict[int, np.ndarray] = {}
    c = av.open(video)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    tb = float(s.time_base)
    try:
        s.codec_context.skip_loop_filter = "ALL"
    except Exception:
        pass
    try:
        for cl in clusters:
            t_start = float(times[cl[0]])
            t_end = float(times[cl[-1]])
            need = set(cl)
            c.seek(tl_origin + int(max(0.0, t_start - 0.8) / tb), stream=s, backward=True, any_frame=False)
            for f in c.decode(s):
                ft = float((f.pts - tl_origin) * tb) if f.pts is not None else float(f.time)
                if ft < t_start - 0.08:
                    continue
                idx = min(len(times) - 1, max(0, int(np.searchsorted(times, ft - 1e-4))))
                if idx + 1 < len(times) and abs(float(times[idx + 1]) - ft) < abs(float(times[idx]) - ft):
                    idx += 1
                if idx in need:
                    out[idx] = luma(f, x, y, w, h).copy()
                if ft > t_end + 0.04:
                    break
    finally:
        c.close()
    return out


def _finish(s: Segment) -> None:
    """Choose the representative frame (highest text coverage, centered) and text bounding box."""
    frames = sorted(s.crops)
    mid = (s.start + s.end) / 2
    best = max(frames, key=lambda f: (s.crops[f][1] >= 0.9 * s.peak, -abs(f - mid)))
    s.best = best
    zone = s.crops[best][0]
    m = text_mask(cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY))
    ys, xs = np.nonzero(m)
    if len(xs):
        s.bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    else:
        s.bbox = (0, 0, zone.shape[1], zone.shape[0])
    # Keep 5 key crops: start, 1/4, best, 3/4, and end (to detect wipes/cuts without re-decoding).
    keep = {frames[0], frames[len(frames) // 4], best, frames[(3 * len(frames)) // 4], frames[-1]}
    s.crops = {k: s.crops[k][0] for k in keep}


def tight(zone: np.ndarray, bbox, pad=14, min_h=72) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    h, w = zone.shape[:2]
    crop = zone[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
    if crop.size == 0:
        crop = zone
    if crop.shape[0] < min_h:
        f = min_h / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * f), min_h), interpolation=cv2.INTER_CUBIC)
    return crop



def auto_zone(video: str, samples=48, band=0.45, log=None, candidates=False, t0=0.0, t1=None):
    """Find candidate dialogue bands using row votes: each sample counts dense rows
    of outlined white text whose extent is centered. Returns up to 5 candidate bands
    (with sample crops) for the decision model to choose from. Pixel statistics only.
    """
    import av
    c = av.open(video)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    try:
        s.codec_context.skip_loop_filter = "ALL"
        s.codec_context.skip_frame = "NONKEY"
    except Exception:
        pass
    dur = float(c.duration / 1e6)
    a0, a1 = (t0, t1 or dur) if (t1 or t0) else (dur * 0.06, dur * 0.94)
    votes = None
    rows_of = []       # (sample, voted_rows, lower_image)
    got = 0
    try:
        W = int(s.codec_context.width)
        H = int(s.codec_context.height)
        y0 = int(H * (1 - band))
        bh = H - y0
        votes = np.zeros(bh, np.float32)
        for k in range(samples):
            t = a0 + (a1 - a0) * k / max(1, samples - 1)
            c.seek(int(t / s.time_base), stream=s, backward=True, any_frame=False)
            frame = next(c.decode(s))
            part = luma(frame, 0, y0, W, bh)
            m = text_mask(part)
            black = part.max(1) < 24     # Black bars and their edges.
            edge = cv2.dilate(black.astype(np.uint8)[:, None], np.ones((9, 1), np.uint8))[:, 0].astype(bool)
            m[edge] = False
            m[:, :int(W * 0.15)] = False
            m[:, int(W * 0.85):] = False
            prof = m.sum(1)
            if prof.max() < 6:
                got += 1
                continue
            dense = np.nonzero(prof >= max(6, 0.35 * prof.max()))[0]
            xs = np.nonzero(m[dense].any(0))[0]
            if abs((xs.min() + xs.max()) / 2 - W / 2) < 0.12 * W:
                votes[dense] += 1
                rows_of.append((k, dense, zone_bgr(frame, 0, y0, W, bh)))
            got += 1
    finally:
        c.close()
    zones = []
    if votes is not None and votes.max() >= 2:
        sm = np.convolve(votes, np.ones(9) / 9, mode="same")
        work = sm.copy()
        top = sm.max()
        while len(zones) < 5 and work.max() >= 0.15 * top:
            pk = int(work.argmax())
            thr = 0.5 * work[pk]
            lo = hi = pk
            while lo > 0 and sm[lo - 1] >= thr and pk - lo < 45:
                lo -= 1
            while hi < len(sm) - 1 and sm[hi + 1] >= thr and hi - pk < 45:
                hi += 1
            work[max(0, lo - 20):hi + 21] = 0
            hb = hi - lo + 1
            pad = max(18, int(hb * 0.80))
            y = max(0, y0 + lo - pad)
            h = min(H - y, hb + 2 * pad)
            x0, x1 = int(W * 0.08) - 40, int(W * 0.92) + 40
            hits = [(kk, im) for kk, rows, im in rows_of if ((rows >= lo) & (rows <= hi)).any()]
            step = max(1, len(hits) // 10)
            crops = [im[max(0, y - y0):max(0, y - y0) + h, max(0, x0):min(W, x1)] for _, im in hits[::step][:10]]
            crops = [cc for cc in crops if cc.size]
            zones.append(((max(0, x0), y, min(W, x1) - max(0, x0), h), crops))
    if not zones:
        h = int(H * 0.16)
        zones = [((int(W * 0.1), int(H * 0.82), int(W * 0.8), min(h, H - int(H * 0.82))), [])]
    if log:
        for (z, cr) in zones:
            log(f"      candidate zone: x={z[0]} y={z[1]} w={z[2]} h={z[3]} ({len(cr)} samples)")
    return zones if candidates else zones[0][0]


def _dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 4), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).tobytes()


def choose_zone(video: str, decide=None, log=None, t0=0.0, t1=None, with_score=False):
    """Choose an automatic subtitle zone; if multiple candidates exist, the decision model picks the one with subtitles.

    Score = samples with text according to the model × variety (distinct texts): credits and
    fixed signs repeat across samples, whereas dialogue subtitles change.
    """
    zones = auto_zone(video, log=log, candidates=True, t0=t0, t1=t1)
    if decide is None:
        return (zones[0][0], 0.0) if with_score else zones[0][0]
    scores = []
    for z, crops in zones:
        if not crops:
            scores.append(0.0)
            continue
        probs = [decide(c) for c in crops]
        texty = [c for c, p in zip(crops, probs) if p >= 0.7]
        variety = len({_dhash(c) for c in texty}) / max(1, len(crops))
        scores.append(len(texty) / len(crops) * variety * min(1.0, len(crops) / 6))
    best = max(range(len(zones)), key=scores.__getitem__)
    if log:
        log("      Candidate scores: " + ", ".join(f"{s:.2f}" for s in scores))
        if scores[best] < 0.2:
            log("      WARNING: no band appears to contain embedded dialogue subtitles "
                "(clean video?). The result will contain at most signs or credits.")
    return (zones[best][0], scores[best]) if with_score else zones[best][0]


def score_rect(video: str, rect, decide, t0=0.0, t1=None, samples=32):
    """Score a specific zone (e.g., remembered from another episode in the series) using the
    same criteria as choose_zone: text samples × variety."""
    import av
    x, y, w, h = rect
    c = av.open(video)
    st = c.streams.video[0]
    st.thread_type = "AUTO"
    try:
        st.codec_context.skip_loop_filter = "ALL"
        st.codec_context.skip_frame = "NONKEY"
    except Exception:
        pass
    dur = float(c.duration / 1e6)
    a0, a1 = (t0, t1 or dur) if (t1 or t0) else (dur * 0.06, dur * 0.94)
    crops = []
    try:
        for k in range(samples):
            t = a0 + (a1 - a0) * k / max(1, samples - 1)
            c.seek(int(t / st.time_base), stream=st, backward=True, any_frame=False)
            frame = next(c.decode(st))
            prof = text_mask(luma(frame, x, y, w, h)).sum(1)
            if prof.max() >= 6:          # Only samples with some text in the band.
                crops.append(zone_bgr(frame, x, y, w, h))
    finally:
        c.close()
    if not crops:
        return 0.0
    step = max(1, len(crops) // 10)
    crops = crops[::step][:10]
    texty = [z for z in crops if decide(z) >= 0.7]
    variety = len({_dhash(z) for z in texty}) / max(1, len(crops))
    return len(texty) / len(crops) * variety * min(1.0, len(crops) / 6)
