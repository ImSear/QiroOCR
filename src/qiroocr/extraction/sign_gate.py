"""Fast neural filter QiroSign Vision (ONNX) and NONREF decoding for signs."""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Callable

import av
import cv2
import numpy as np

from qiroocr.extraction.hardware import detect_hardware
from qiroocr.extraction.onnx_ocr import _session, available as onnx_available, pick_provider_ex
from qiroocr.extraction.timeline import FrameView

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "qiro_sign_vision.onnx"
META_PATH = ROOT / "models" / "qiro_sign_vision.json"
LEGACY_MODEL_PATH = ROOT / "models" / "donghua_sign_net.onnx"
LEGACY_META_PATH = ROOT / "models" / "donghua_sign_net.json"

GATE_W = 320
GATE_H = 192
THUMB_W = 160
THUMB_H = 90

_GATE_SESSION_LOCK = threading.Lock()
_GATE_SESSIONS: dict[tuple[str, str, int, int], tuple[Any, threading.Lock]] = {}


def _resolve_model_paths(model_path: Path | str | None = None, meta_path: Path | str | None = None) -> tuple[Path, Path]:
    if model_path is not None:
        mp = Path(model_path)
    elif MODEL_PATH.exists() or not LEGACY_MODEL_PATH.exists():
        mp = MODEL_PATH
    else:
        mp = LEGACY_MODEL_PATH

    if meta_path is not None:
        mep = Path(meta_path)
    elif META_PATH.exists() or not LEGACY_META_PATH.exists():
        mep = META_PATH
    else:
        mep = LEGACY_META_PATH
    return mp, mep


def gate_available(model_path: Path | str | None = None) -> bool:
    """Return True if onnxruntime is available and the QiroSign Vision model exists."""
    p, _ = _resolve_model_paths(model_path=model_path)
    return bool(onnx_available() and p.exists())


def _get_cached_gate_session(
    model_path: Path,
    provider: str,
    device_id: int,
    intra_threads: int,
) -> tuple[Any, threading.Lock]:
    key = (str(model_path.resolve()), provider, int(device_id), int(intra_threads))
    with _GATE_SESSION_LOCK:
        cached = _GATE_SESSIONS.get(key)
        if cached is not None:
            return cached
        if provider == "CPUExecutionProvider":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, int(intra_threads))
            opts.inter_op_num_threads = 1
            # Avoid active spin-wait in QiroSign Vision's CPU pool while OnnxDetection/OnnxRecognition run.
            try:
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            except Exception:
                pass
            sess = ort.InferenceSession(str(model_path.resolve()), sess_options=opts, providers=["CPUExecutionProvider"])
        else:
            sess = _session(model_path, provider, device_id=device_id, intra_threads=intra_threads)
        entry = (sess, threading.Lock())
        _GATE_SESSIONS[key] = entry
        return entry


class SignGatekeeper:
    """Run QiroSign Vision in batches using ONNX Runtime (CPU / DirectML / CUDA)."""

    def __init__(
        self,
        g_cfg: dict | None = None,
        model_path: Path | str | None = None,
        meta_path: Path | str | None = None,
    ) -> None:
        self.model_path, self.meta_path = _resolve_model_paths(model_path=model_path, meta_path=meta_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Missing QiroSign Vision neural model: {self.model_path}")

        cfg = dict(g_cfg or {})
        gate_dev = str(cfg.get("sign_gate_device", "cpu") or "cpu").lower()
        dev = str(cfg.get("device", "gpu") or "gpu").lower()
        onnx_pref = str(cfg.get("ocr_onnx_device", "auto") or "auto").lower()
        # Default to CPUExecutionProvider (~900 FPS on 8 threads, 0 VRAM) to avoid competing
        # or colliding with shared_pool DirectML sessions during refine_boundaries.
        if gate_dev in ("dml", "cuda", "gpu") and dev != "cpu" and onnx_pref != "cpu":
            provider, device_id, _ = pick_provider_ex(gate_dev if gate_dev in ("dml", "cuda") else onnx_pref)
        else:
            provider, device_id = "CPUExecutionProvider", 0

        # Use up to half the physical cores (max 4) without spin-wait to avoid thread/cache
        # contention with OnnxDetection and OnnxRecognition on CPU.
        explicit_intra = cfg.get("sign_gate_intra_threads")
        if explicit_intra is not None:
            intra = max(1, int(explicit_intra))
        else:
            phys = int(detect_hardware().get("physical_cores", 4) or 4)
            intra = max(1, min(4, phys // 2 if phys >= 4 else phys))
        self.provider = provider
        self.device_id = int(device_id)
        self.intra_threads = int(intra)
        self.session, self._run_lock = _get_cached_gate_session(
            self.model_path, provider, device_id=self.device_id, intra_threads=intra
        )
        self.input_name = self.session.get_inputs()[0].name
        self.recommended_threshold = 0.25
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.recommended_threshold = float(meta.get("recommended_threshold", 0.25))
            except Exception:
                pass

    def predict_batch(self, rgb_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a list of RGB images (H,W,3) and return ``(probs[N], heatmaps[N,12,20])``."""
        if not rgb_list:
            return np.zeros((0,), dtype=np.float32), np.zeros((0, 12, 20), dtype=np.float32)
        n = len(rgb_list)
        nhwc = np.empty((n, GATE_H, GATE_W, 3), dtype=np.uint8)
        for i, im in enumerate(rgb_list):
            if im.shape[0] != GATE_H or im.shape[1] != GATE_W:
                nhwc[i] = cv2.resize(im, (GATE_W, GATE_H), interpolation=cv2.INTER_AREA)
            else:
                nhwc[i] = im
        arr = np.ascontiguousarray(nhwc.transpose(0, 3, 1, 2), dtype=np.float32)
        arr *= np.float32(1.0 / 255.0)
        with self._run_lock:
            probs, heatmaps = self.session.run(None, {self.input_name: arr})
        probs = np.asarray(probs, dtype=np.float32).reshape(-1)
        hms = np.asarray(heatmaps, dtype=np.float32)
        if hms.ndim == 4 and hms.shape[1] == 1:
            hms = hms[:, 0, :, :]
        return probs, hms


def heatmap_rois(
    heatmap: np.ndarray,
    width: int,
    height: int,
    dlg_rects: list[tuple[int, int, int, int]],
    thresh: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    """Convert a 12x20 heatmap into padded native ROIs (x0, y0, x1, y1)."""
    if heatmap is None or heatmap.size == 0:
        return []
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim == 3:
        hm = hm[0]
    gh, gw = hm.shape[:2]
    mask = (hm >= float(thresh)).astype(np.uint8)
    rois: list[tuple[int, int, int, int]] = []

    if mask.any():
        num, _lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for cid in range(1, num):
            x, y, bw, bh, _area = stats[cid]
            pad_x = max(48, int(round(width * 0.08)))
            pad_y = max(40, int(round(height * 0.10)))
            x0 = max(0, int(x * width / gw) - pad_x)
            y0 = max(0, int(y * height / gh) - pad_y)
            x1 = min(width, int(np.ceil((x + bw) * width / gw)) + pad_x)
            y1 = min(height, int(np.ceil((y + bh) * height / gh)) + pad_y)
            rois.append((x0, y0, x1, y1))
    else:
        py, px = np.unravel_index(int(np.argmax(hm)), hm.shape)
        cx = int((px + 0.5) * width / gw)
        cy = int((py + 0.5) * height / gh)
        half_w = max(160, int(width * 0.22))
        half_h = max(120, int(height * 0.24))
        rois.append((
            max(0, cx - half_w),
            max(0, cy - half_h),
            min(width, cx + half_w),
            min(height, cy + half_h),
        ))

    # Clip the dialogue zone if the ROI sits above it and overlaps horizontally, then merge ROIs.
    cleaned: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in rois:
        for dx0, dy0, dx1, _dy1 in dlg_rects:
            if x1 <= dx0 or x0 >= dx1:
                continue
            cy = (y0 + y1) * 0.5
            if cy < dy0 and y1 > dy0:
                y1 = max(y0 + 32, int(dy0))
        if x1 - x0 >= 32 and y1 - y0 >= 32:
            cleaned.append((x0, y0, x1, y1))

    cleaned.sort()
    merged: list[tuple[int, int, int, int]] = []
    for rx0, ry0, rx1, ry1 in cleaned:
        did_merge = False
        for i, (mx0, my0, mx1, my1) in enumerate(merged):
            ix = max(0, min(rx1, mx1) - max(rx0, mx0))
            iy = max(0, min(ry1, my1) - max(ry0, my0))
            inter = ix * iy
            area_min = max(1, min((rx1 - rx0) * (ry1 - ry0), (mx1 - mx0) * (my1 - my0)))
            if inter / area_min >= 0.35:
                merged[i] = (min(mx0, rx0), min(my0, ry0), max(mx1, rx1), max(my1, ry1))
                did_merge = True
                break
        if not did_merge:
            merged.append((rx0, ry0, rx1, ry1))
    return merged


def uncovered_heatmap_rois(
    heatmap: np.ndarray | None,
    covered_boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    dlg_rects: list[tuple[int, int, int, int]],
    thresh: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    """Return heatmap ROIs outside boxes already locked by active tracks."""
    if heatmap is None or heatmap.size == 0:
        return []
    hm = np.array(heatmap, dtype=np.float32, copy=True)
    if hm.ndim == 3:
        hm = hm[0]
    gh, gw = hm.shape[:2]
    inv_w = gw / max(1.0, float(width))
    inv_h = gh / max(1.0, float(height))
    for bx0, by0, bx1, by1 in covered_boxes:
        cx0 = max(0, int(math.floor(bx0 * inv_w)) - 2)
        cy0 = max(0, int(math.floor(by0 * inv_h)) - 2)
        cx1 = min(gw, int(math.ceil(bx1 * inv_w)) + 2)
        cy1 = min(gh, int(math.ceil(by1 * inv_h)) + 2)
        hm[cy0:cy1, cx0:cx1] = 0.0
    if float(hm.max()) < float(thresh):
        return []
    return heatmap_rois(hm, width, height, dlg_rects, thresh=thresh)


def _scale_dlg_rects(
    dlg_rects: list[tuple[int, int, int, int]] | None,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    if not dlg_rects:
        return []
    sx = THUMB_W / max(1.0, float(width))
    sy = THUMB_H / max(1.0, float(height))
    out: list[tuple[int, int, int, int]] = []
    for dx0, dy0, dx1, dy1 in dlg_rects:
        x0 = max(0, int(dx0 * sx))
        x1 = min(THUMB_W, int(math.ceil(dx1 * sx)))
        y0 = max(0, int(dy0 * sy))
        y1 = min(THUMB_H, int(math.ceil(dy1 * sy)))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def _fast_luma_thumb_av(
    av_frame,
    dlg_rects_small: list[tuple[int, int, int, int]],
) -> np.ndarray | None:
    """Extract a 160x90 luma thumbnail in <0.05 ms directly from the Y plane (no RGB/BGR conversion)."""
    name = getattr(getattr(av_frame, "format", None), "name", "")
    w, h = int(av_frame.width), int(av_frame.height)
    try:
        p = av_frame.planes[0]
        if name in ("yuv420p", "yuv422p", "yuv444p", "yuvj420p", "yuvj422p", "yuvj444p", "nv12", "nv21"):
            y = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:h, :w]
            if w >= 960 and h >= 540:
                y = y[::4, ::4]
            elif w >= 480 and h >= 270:
                y = y[::2, ::2]
            small = cv2.resize(y, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        elif name in ("yuv420p10le", "yuv422p10le", "yuv444p10le", "p010le"):
            y16 = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[:h, :w]
            if w >= 960 and h >= 540:
                y16 = y16[::4, ::4]
            elif w >= 480 and h >= 270:
                y16 = y16[::2, ::2]
            shift = 8 if name == "p010le" else 2
            y8 = (y16 >> shift).astype(np.uint8)
            small = cv2.resize(y8, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        else:
            return None
        for x0, y0, x1, y1 in dlg_rects_small:
            small[y0:y1, x0:x1] = 0
        return small
    except Exception:
        return None


def _thumb_is_static(prev_thumb: np.ndarray | None, thumb: np.ndarray | None) -> bool:
    if prev_thumb is None or thumb is None or prev_thumb.shape != thumb.shape:
        return False
    diff = cv2.absdiff(thumb, prev_thumb)
    if float(diff.mean()) > 1.0:
        return False
    blocks = diff.reshape(6, 15, 10, 16).mean(axis=(1, 3))
    return float(blocks.max()) < 3.5


def _frame_to_gate_rgb(av_frame) -> np.ndarray:
    """Convert ``av.VideoFrame`` to 320x192 RGB avoiding slow 1080p ``swscale`` (~5-15x faster)."""
    name = getattr(getattr(av_frame, "format", None), "name", "")
    w, h = int(av_frame.width), int(av_frame.height)
    try:
        if name in ("yuv420p", "yuvj420p"):
            py, pu, pv = av_frame.planes[0], av_frame.planes[1], av_frame.planes[2]
            y = np.frombuffer(py, np.uint8).reshape(py.height, py.line_size)[:h, :w]
            u = np.frombuffer(pu, np.uint8).reshape(pu.height, pu.line_size)[:h // 2, :w // 2]
            v = np.frombuffer(pv, np.uint8).reshape(pv.height, pv.line_size)[:h // 2, :w // 2]
            if w >= 1280 and h >= 720:
                y = y[::2, ::2]
                u = u[::2, ::2]
                v = v[::2, ::2]
            ys = cv2.resize(y, (GATE_W, GATE_H), interpolation=cv2.INTER_LINEAR)
            us = cv2.resize(u, (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            vs = cv2.resize(v, (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            yuv = np.empty((GATE_H * 3 // 2, GATE_W), dtype=np.uint8)
            yuv[:GATE_H] = ys
            yuv[GATE_H:GATE_H + GATE_H // 4] = us.reshape(GATE_H // 4, GATE_W)
            yuv[GATE_H + GATE_H // 4:] = vs.reshape(GATE_H // 4, GATE_W)
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
        if name == "yuv420p10le":
            py, pu, pv = av_frame.planes[0], av_frame.planes[1], av_frame.planes[2]
            y = np.frombuffer(py, np.uint16).reshape(py.height, py.line_size // 2)[:h, :w]
            u = np.frombuffer(pu, np.uint16).reshape(pu.height, pu.line_size // 2)[:h // 2, :w // 2]
            v = np.frombuffer(pv, np.uint16).reshape(pv.height, pv.line_size // 2)[:h // 2, :w // 2]
            if w >= 1280 and h >= 720:
                y = y[::2, ::2]
                u = u[::2, ::2]
                v = v[::2, ::2]
            ys = cv2.resize((y >> 2).astype(np.uint8), (GATE_W, GATE_H), interpolation=cv2.INTER_LINEAR)
            us = cv2.resize((u >> 2).astype(np.uint8), (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            vs = cv2.resize((v >> 2).astype(np.uint8), (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            yuv = np.empty((GATE_H * 3 // 2, GATE_W), dtype=np.uint8)
            yuv[:GATE_H] = ys
            yuv[GATE_H:GATE_H + GATE_H // 4] = us.reshape(GATE_H // 4, GATE_W)
            yuv[GATE_H + GATE_H // 4:] = vs.reshape(GATE_H // 4, GATE_W)
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
        if name == "nv12":
            py, puv = av_frame.planes[0], av_frame.planes[1]
            y = np.frombuffer(py, np.uint8).reshape(py.height, py.line_size)[:h, :w]
            uv = np.frombuffer(puv, np.uint8).reshape(puv.height, puv.line_size)[:h // 2, :w]
            u = uv[:, 0::2]
            v = uv[:, 1::2]
            if w >= 1280 and h >= 720:
                y = y[::2, ::2]
                u = u[::2, ::2]
                v = v[::2, ::2]
            ys = cv2.resize(y, (GATE_W, GATE_H), interpolation=cv2.INTER_LINEAR)
            us = cv2.resize(u, (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            vs = cv2.resize(v, (GATE_W // 2, GATE_H // 2), interpolation=cv2.INTER_LINEAR)
            yuv = np.empty((GATE_H * 3 // 2, GATE_W), dtype=np.uint8)
            yuv[:GATE_H] = ys
            yuv[GATE_H:GATE_H + GATE_H // 4] = us.reshape(GATE_H // 4, GATE_W)
            yuv[GATE_H + GATE_H // 4:] = vs.reshape(GATE_H // 4, GATE_W)
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
    except Exception:
        pass
    return av_frame.reformat(width=GATE_W, height=GATE_H, format="rgb24").to_ndarray()


def _frame_to_span_target(f_idx: int, spans: list[tuple[int, int]], stride: int) -> int | None:
    for a, b in spans:
        if f_idx < a:
            return a
        if f_idx <= b:
            return ((f_idx - a) // stride + 1) * stride + a
    return None


def _iter_sampled_nonref_frames(
    video_path: str,
    info,
    spans: list[tuple[int, int]],
    stride: int,
    is_cancelled: Callable | None = None,
    *,
    dlg_rects_small: list[tuple[int, int, int, int]] | None = None,
    skip_static: bool = False,
):
    """Single generator over NONREF decoding.

    By default yields ``(f_idx, av_frame, rgb_320x192)``; when ``skip_static=True`` it
    skips ``_frame_to_gate_rgb`` on static scenes and yields ``(f_idx, None, None)``.
    """
    fps = float(info.fps or 25.0)
    first_frame = spans[0][0]
    last_frame = spans[-1][1]
    dlg_sm = dlg_rects_small or []
    prev_thumb: np.ndarray | None = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.skip_frame = "NONREF"
        tb = float(stream.time_base)
        origin = info.timeline.origin_pts if info.timeline else 0

        if first_frame > max(5, round(fps * 3.0)):
            sec0 = info.timeline.seconds(first_frame) if info.timeline else (first_frame / fps)
            offset = origin + int(max(0.0, sec0 - 0.5) / tb)
            container.seek(offset, stream=stream, backward=True)

        next_due = first_frame
        for frame in container.decode(stream):
            if is_cancelled and is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                raise ExtractionCancelled()
            if frame.pts is None:
                continue
            sec = float((frame.pts - origin) * tb)
            f_idx = info.timeline.index(sec) if info.timeline else max(0, int(round(sec * fps)))
            if f_idx > last_frame:
                break
            if f_idx < next_due:
                continue
            if not any(a <= f_idx <= b for a, b in spans):
                nxt = _frame_to_span_target(f_idx, spans, stride)
                if nxt is None:
                    break
                next_due = nxt
                continue

            if skip_static:
                thumb = _fast_luma_thumb_av(frame, dlg_sm)
                if _thumb_is_static(prev_thumb, thumb):
                    yield f_idx, None, None
                else:
                    prev_thumb = thumb
                    rgb = _frame_to_gate_rgb(frame)
                    yield f_idx, frame, rgb
            else:
                rgb = _frame_to_gate_rgb(frame)
                yield f_idx, frame, rgb

            nxt = _frame_to_span_target(f_idx, spans, stride)
            next_due = (last_frame + 1) if nxt is None else nxt
            if next_due > last_frame:
                break


def stream_gated_frames_nonref(
    video_path: str,
    info,
    spans: list[tuple[int, int]],
    stride: int,
    gate: SignGatekeeper,
    batch_size: int = 32,
    gate_thresh: float | None = None,
    progress: Callable | None = None,
    is_cancelled: Callable | None = None,
    stats_out: dict | None = None,
    *,
    dlg_rects: list[tuple[int, int, int, int]] | None = None,
    return_views: bool = False,
    skip_static: bool = False,
):
    """Single NONREF pass: skip static scenes, filter with QiroSign Vision, yield +-1 candidates.

    When ``return_views=True``, yields lazy ``FrameView`` instead of converting the entire
    1080p frame to BGR24. When ``skip_static=True``, static frames following a positive
    candidate are emitted as ``(f_idx, None, last_prob, last_hm)`` to extend tracks without
    re-running the gate or OCR.
    """
    if not spans:
        return
    eff_thresh = float(gate.recommended_threshold if gate_thresh is None else gate_thresh)
    total_est = max(1, sum((b - a) // stride + 1 for a, b in spans))
    dlg_sm = _scale_dlg_rects(dlg_rects, int(getattr(info, "width", 1920) or 1920), int(getattr(info, "height", 1080) or 1080))

    # Each item in pending: (f_idx, av_frame | None, rgb | None)
    pending: list[tuple[int, object, np.ndarray | None]] = []
    prev_item: tuple[int, object, float, np.ndarray] | None = None
    last_pos_prob = 0.0
    last_pos_hm: np.ndarray | None = None
    last_was_pos = False
    last_emitted = -1
    emit_next = False
    screened = 0
    gate_eval = 0
    skipped_static = 0
    emitted = 0

    def _wrap(av_f):
        return FrameView(av_f) if return_views else av_f.to_ndarray(format="bgr24")

    def _emit_batch():
        nonlocal prev_item, last_pos_prob, last_pos_hm, last_was_pos, last_emitted, emit_next
        nonlocal screened, gate_eval, skipped_static, emitted
        if not pending:
            return []
        eval_items = [item for item in pending if item[2] is not None]
        if eval_items:
            probs, hms = gate.predict_batch([item[2] for item in eval_items])
            gate_eval += len(eval_items)
        else:
            probs = np.zeros((0,), dtype=np.float32)
            hms = np.zeros((0, 12, 20), dtype=np.float32)

        eval_cursor = 0
        ready: list[tuple[int, object, float, np.ndarray]] = []
        for f_idx, av_f, rgb in pending:
            screened += 1
            if rgb is None:
                skipped_static += 1
                if last_was_pos and last_pos_hm is not None and f_idx > last_emitted:
                    ready.append((f_idx, None, last_pos_prob, last_pos_hm))
                    last_emitted = f_idx
                    emitted += 1
                continue

            pf = float(probs[eval_cursor])
            hm = hms[eval_cursor]
            eval_cursor += 1
            is_pos = pf >= eff_thresh
            if is_pos:
                if prev_item is not None and prev_item[0] > last_emitted:
                    pf_idx, p_av, pp, phm = prev_item
                    if pp >= 0.05 or float(np.max(phm)) >= 0.18:
                        # Propagate current heatmap to previous frame so ROI crop covers the sign.
                        comb_hm = np.maximum(phm, hm)
                        ready.append((pf_idx, _wrap(p_av), pp, comb_hm))
                    last_emitted = pf_idx
                    emitted += 1
                if f_idx > last_emitted:
                    ready.append((f_idx, _wrap(av_f), pf, hm))
                    last_emitted = f_idx
                    emitted += 1
                emit_next = True
                last_was_pos = True
                last_pos_prob = pf
                last_pos_hm = hm
            elif emit_next:
                if f_idx > last_emitted:
                    if pf >= 0.05 or float(np.max(hm)) >= 0.18:
                        comb_hm = np.maximum(hm, last_pos_hm) if last_pos_hm is not None else hm
                        ready.append((f_idx, _wrap(av_f), pf, comb_hm))
                    last_emitted = f_idx
                    emitted += 1
                emit_next = False
                last_was_pos = False
            else:
                last_was_pos = False
            prev_item = (f_idx, av_f, pf, hm)
        pending.clear()
        return ready

    eval_in_pending = 0
    bs = max(4, batch_size)
    for item in _iter_sampled_nonref_frames(
        video_path,
        info,
        spans,
        stride,
        is_cancelled,
        dlg_rects_small=dlg_sm,
        skip_static=skip_static,
    ):
        pending.append(item)
        if item[2] is not None:
            eval_in_pending += 1
        if eval_in_pending >= bs or len(pending) >= bs * 2:
            for out in _emit_batch():
                yield out
            eval_in_pending = 0
            if progress is not None:
                progress("signs", min(screened, total_est), total_est, f"QiroSign Vision ({emitted}/{screened})")

    for out in _emit_batch():
        yield out
    if stats_out is not None:
        stats_out["screened"] = screened
        stats_out["gate_evaluated"] = gate_eval
        stats_out["skipped_static"] = skipped_static
        stats_out["candidates"] = emitted
        stats_out["threshold"] = eff_thresh


def screen_video_nonref(
    video_path: str,
    info,
    spans: list[tuple[int, int]],
    stride: int,
    gate: SignGatekeeper,
    batch_size: int = 32,
    gate_thresh: float | None = None,
    progress: Callable | None = None,
    is_cancelled: Callable | None = None,
) -> tuple[dict[int, tuple[float, np.ndarray]], int]:
    """Scan video with ``skip_frame='NONREF'`` decoding and QiroSign Vision filtering."""
    if not spans:
        return {}, 0
    eff_thresh = float(gate.recommended_threshold if gate_thresh is None else gate_thresh)
    total_est = max(1, sum((b - a) // stride + 1 for a, b in spans))

    sampled_indices: list[int] = []
    sampled_scores: list[tuple[float, np.ndarray]] = []
    pending_idx: list[int] = []
    pending_rgb: list[np.ndarray] = []

    def _flush() -> None:
        if not pending_rgb:
            return
        probs, hms = gate.predict_batch(pending_rgb)
        for f_idx, p, hm in zip(pending_idx, probs, hms):
            sampled_indices.append(int(f_idx))
            sampled_scores.append((float(p), hm))
        pending_idx.clear()
        pending_rgb.clear()

    for f_idx, _frame, rgb in _iter_sampled_nonref_frames(video_path, info, spans, stride, is_cancelled):
        pending_idx.append(f_idx)
        pending_rgb.append(rgb)
        if len(pending_rgb) >= max(4, batch_size):
            _flush()
            if progress is not None:
                done = len(sampled_indices)
                progress("signs", min(done, total_est), total_est, f"QiroSign Vision ({done}/{total_est})")
    _flush()

    if not sampled_indices:
        return {}, 0

    keep_pos: set[int] = set()
    for pos, (prob, _hm) in enumerate(sampled_scores):
        if prob >= eff_thresh:
            keep_pos.add(pos)
            if pos > 0:
                keep_pos.add(pos - 1)
            if pos + 1 < len(sampled_indices):
                keep_pos.add(pos + 1)

    candidates: dict[int, tuple[float, np.ndarray]] = {}
    for pos in sorted(keep_pos):
        candidates[sampled_indices[pos]] = sampled_scores[pos]
    return candidates, len(sampled_indices)
