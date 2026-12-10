"""Multi-zone OCR in a SINGLE decode pass.

Replaces ``videocr.video.Video.run_ocr``, which only supports a single crop, does not expose
per-line confidence, and only reports progress by writing a tqdm bar to stdout. The remaining
utilities (``PredictedFrames``, ``PredictedSubtitle`` grouping/confidence voting, and frame/timestamp
helpers) are preserved.

Key design: N zones do NOT require N passes through the video. The union span across all zones is
decoded once, and active zones are cropped per frame on demand.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
from difflib import SequenceMatcher
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from qiroocr.extraction import time_utils as vc_utils
from qiroocr.extraction.ocr_types import PredictedFrames, PredictedSubtitle

from qiroocr.extraction.paddle_runner import OcrPool, normalize_output
from qiroocr.models import ExtractedSub, Zone
from qiroocr.extraction.signs import SignTracker, SIGN_ZONE, rect
from qiroocr.extraction.timeline import AvCapture, RoiCache, load_timeline
from qiroocr.extraction.prefetch import frames as decoded_frames

# phase ("prep" | "ocr" | "lens"), done, total, message
ProgressCb = Callable[[str, int, int, str], None]
CancelCb = Callable[[], bool]
# partial subtitles per zone, last processed frame, first frame, total steps
CheckpointCb = Callable[[dict, int, int, int], None]


class ExtractionCancelled(Exception):
    """Raised when the user clicks Stop / cancels extraction."""


@dataclass
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    num_frames: int
    timeline: object = None

    def seconds(self) -> float:
        return self.num_frames / self.fps if self.fps else 0.0


def probe(video_path: str, is_cancelled=None) -> VideoInfo:
    cap = AvCapture(video_path, is_cancelled=is_cancelled)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")
    try:
        return VideoInfo(
            path=video_path,
            fps=cap.get(cv2.CAP_PROP_FPS) or 0.0,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            num_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            timeline=cap.timeline,
        )
    finally:
        cap.release()


@dataclass
class _ZoneRun:
    """Per-zone runtime state during video traversal."""

    zone: Zone
    x0: int
    y0: int
    x1: int
    y1: int
    # Frame intervals (first, last) processed for this zone. Usually one span, though
    # a zone may specify multiple ranges with gaps in between.
    spans: list[tuple[int, int]]
    lang: str
    conf: float          # 0..1, as expected by PredictedFrames
    sim_threshold: int
    # Expected scripts for the zone's language (e.g. {"cjk"}); None disables foreign-box filtering.
    profile: frozenset | None = None
    prev_grey: np.ndarray | None = None
    last_pred: PredictedFrames | None = None
    frames: list[PredictedFrames] = field(default_factory=list)
    # Text-mask change detection (see _prepare_zone_frame)
    change_detect: str = "mask"
    recheck_frames: int = 12
    prev_mask: np.ndarray | None = None
    prev_mask_d: np.ndarray | None = None
    since_ocr: int = 0
    mask_log: dict = field(default_factory=dict)    # frame -> (mask pixel count, diff ratio vs previous)
    skipped: list = field(default_factory=list)   # skipped (frame, crop) candidates to recover fades

    @property
    def first(self) -> int:
        return self.spans[0][0]

    @property
    def last(self) -> int:
        return self.spans[-1][1]

    def active_at(self, index: int) -> bool:
        return any(a <= index <= b for a, b in self.spans)


def _time_seconds(text):
    return sum(float(value)*60**i for i,value in enumerate(reversed(text.split(":"))))


def _resolve_runs(zones: list[Zone], cfg: dict, info: VideoInfo) -> list[_ZoneRun]:
    """Convert zones into execution state: clamped bounding box and frame spans."""
    runs: list[_ZoneRun] = []
    for zone in zones:
        x, y, w, h = zone.clamped(info.width, info.height)
        if w <= 0 or h <= 0:
            continue

        spans: list[tuple[int, int]] = []
        for t_start, t_end in zone.effective_ranges(cfg):
            first = (info.timeline.index(_time_seconds(t_start)) if info.timeline else vc_utils.get_frame_index(t_start, info.fps)) if t_start else 0
            last = ((info.timeline.index(_time_seconds(t_end)) if info.timeline else vc_utils.get_frame_index(t_end, info.fps))
                    if t_end else info.num_frames) - 1
            first = max(0, first)
            last = min(last, info.num_frames - 1)
            if last < first:
                raise ValueError(
                    f'Zone "{zone.name}" has a range whose start ({t_start}) '
                    f"is after its end ({t_end})."
                )
            spans.append((first, last))
        if not spans:
            continue

        lang = zone.effective("lang", cfg) or "ch"
        profile = None
        if cfg.get("drop_foreign_words", True):
            from qiroocr.cleanup.language import profile_for
            scripts = profile_for(lang)
            # Only for non-Latin scripts: in a Latin zone, isolated kanji/foreign glyphs can still be text.
            profile = scripts if "latin" not in scripts else None
        runs.append(_ZoneRun(
            zone=zone,
            x0=x, y0=y, x1=x + w, y1=y + h,
            spans=spans,
            lang=lang,
            conf=float(zone.effective("conf_threshold", cfg)) / 100.0,
            sim_threshold=int(zone.effective("sim_threshold", cfg)),
            profile=profile,
        ))
    return runs


def _resolve_chunks(cfg: dict, on_cpu: bool, total_steps: int, resume_from: int, tracker, global_spans, max_dim: int = 0) -> int:
    if resume_from >= 0 or tracker is not None or cfg.get("scan_only") or not global_spans:
        return 1
    raw = str(cfg.get("ocr_chunks", "1") or "1").strip().lower()
    if raw == "auto":
        # On 4K/UHD, multi-threaded HEVC decoding already saturates the CPU and 3 readers compete for disk/RAM.
        if max_dim >= 2560:
            return 1
        if on_cpu:
            from qiroocr.extraction import onnx_ocr, hardware
            if cfg.get("ocr_backend", "auto") != "paddle" and onnx_ocr.available():
                hw = hardware.detect_hardware()
                chunks = int(hardware.resolve_perf_profile(cfg, hw).get("ocr_chunks", 1))
                if int(hw.get("physical_cores", 4) or 4) <= 8:
                    # On CPUs with <= 8 physical cores, 2 workers x 4 threads performs better and avoids OpenCV/ORT contention.
                    chunks = min(chunks, 2)
            else:
                chunks = 1
        else:
            from qiroocr.validation.runtime import detect_gpu_vram_mb
            vram = detect_gpu_vram_mb()
            if vram >= 40000:
                chunks = 4
            elif vram >= 11500:
                chunks = 3
            elif vram >= 8000:
                chunks = 2
            elif vram == 0 and cfg.get("ocr_backend", "auto") != "paddle":
                from qiroocr.extraction.hardware import resolve_perf_profile
                chunks = int(resolve_perf_profile(cfg).get("ocr_chunks", 1))
            else:
                chunks = 1
    else:
        if on_cpu:
            return 1
        try:
            chunks = max(1, int(raw))
        except ValueError:
            chunks = 1
    if chunks > 1 and total_steps < chunks * 120:
        return 1
    return chunks


def _clip_spans(spans: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in spans:
        ca, cb = max(a, lo), min(b, hi)
        if ca <= cb:
            out.append((ca, cb))
    return out


def _on_cpu_hint(cfg: dict) -> bool:
    mode = str(cfg.get("device", "gpu" if cfg.get("use_gpu") else "cpu") or "auto").lower()
    if mode == "cpu":
        return True
    if mode == "gpu":
        return False
    backend = str(cfg.get("ocr_backend", "auto") or "auto").lower()
    models = str(cfg.get("ocr_models", "auto") or "auto").lower()
    if backend != "paddle" and models != "server":
        from qiroocr.extraction import onnx_ocr
        if onnx_ocr.available():
            onnx_dev = str(cfg.get("ocr_onnx_device", "auto") or "auto").lower()
            prov, _, _ = onnx_ocr.pick_provider_ex(onnx_dev)
            return prov == "CPUExecutionProvider"
    from qiroocr.extraction.paddle_runner import diagnose
    return str(diagnose("auto").get("device", "")).startswith("cpu")


def _can_share_gpu_pool(cfg: dict, on_cpu: bool) -> bool:
    if on_cpu:
        return False
    if str(cfg.get("ocr_backend", "auto") or "auto").lower() == "paddle":
        return False
    if str(cfg.get("ocr_models", "auto") or "auto").lower() == "server":
        return False
    from qiroocr.extraction import onnx_ocr
    return onnx_ocr.available()


def create_ocr_pool(cfg: dict, is_cancelled=None, ocr_reuse_cache=None, intra_threads: int | None = None):
    mode = cfg.get("device", "gpu" if cfg.get("use_gpu") else "cpu")
    try:
        pool = OcrPool(mode, intra_threads=intra_threads)
    except TypeError:
        pool = OcrPool(mode)
    pool.reuse_kernels = cfg.get("speed_reuse_kernels", False)
    if ocr_reuse_cache is not None:
        pool.reuse_cache = ocr_reuse_cache
    if hasattr(pool, "models"):
        pool.models = cfg.get("ocr_models", "auto")
        pool.backend = cfg.get("ocr_backend", "auto")
        pool.onnx_device = cfg.get("ocr_onnx_device", "auto")
    if hasattr(pool, "is_cancelled"):
        pool.is_cancelled = is_cancelled
    return pool


def extract(
    video_path: str,
    zones: list[Zone],
    cfg: dict,
    progress: ProgressCb | None = None,
    is_cancelled: CancelCb | None = None,
    on_checkpoint: CheckpointCb | None = None,
    checkpoint_every_s: float = 20.0,
    resume_from: int = -1,
    resume_subs: dict[str, list[ExtractedSub]] | None = None,
    ocr_reuse_cache=None,
    shared_pool=None,
    keep_pool_open: bool = False,
    info: VideoInfo | None = None,
    roi_cache: RoiCache | None = None,
    ocr_frame_cache: dict | None = None,
) -> tuple[VideoInfo, dict[str, list[ExtractedSub]]]:
    """Run OCR across all zones and return extracted subtitles grouped by ``zone.id``.

    ``on_checkpoint`` is called every ``checkpoint_every_s`` seconds with the grouped subtitles
    so far and the last processed frame index, allowing session recovery without stopping extraction.

    ``resume_from`` / ``resume_subs`` continue a prior pass starting at the next frame while
    preserving previously extracted lines. Per-zone visual state (``prev_grey``) cannot be
    serialized, so the first resumed frame always runs OCR; at worst this splits one line at the
    seam, which subsequent merging reconciles.
    """
    if info is None:
        info = probe(video_path, is_cancelled=is_cancelled) if is_cancelled else probe(video_path)
    if info.fps <= 0:
        raise ValueError("The video reports no FPS; timestamps cannot be mapped to frames.")

    runs = _resolve_runs(zones, cfg, info)
    if not runs:
        raise ValueError("No valid zone to process.")

    frames_to_skip = max(0, int(cfg.get("frames_to_skip", 0) or 0))
    modulo = frames_to_skip + 1
    global_spans = _merge_spans([s for r in runs for s in r.spans])
    global_first = global_spans[0][0]
    global_last = global_spans[-1][1]
    total_steps = sum(_steps_in(a, b, global_first, modulo) for a, b in global_spans)

    signs_cfg = cfg.get("signs", {})
    use_fast_signs = bool(signs_cfg.get("enabled")) and bool(signs_cfg.get("fast_scan", True))
    tracker_enabled = bool(signs_cfg.get("enabled")) and not use_fast_signs
    on_cpu_hint = _on_cpu_hint(cfg)
    chunks = _resolve_chunks(
        cfg,
        on_cpu=on_cpu_hint,
        total_steps=total_steps,
        resume_from=resume_from,
        tracker=True if tracker_enabled else None,
        global_spans=global_spans,
        max_dim=max(info.width, info.height),
    )
    if chunks <= 1:
        res_info, res_by_zone = _extract_single_pass(
            video_path,
            zones,
            cfg,
            info=info,
            progress=progress,
            is_cancelled=is_cancelled,
            on_checkpoint=on_checkpoint,
            checkpoint_every_s=checkpoint_every_s,
            resume_from=resume_from,
            resume_subs=resume_subs,
            ocr_reuse_cache=ocr_reuse_cache,
            shared_pool=shared_pool,
            keep_pool_open=keep_pool_open or (use_fast_signs and not signs_cfg.get("_runner_fast_signs")),
            roi_cache=roi_cache,
            ocr_frame_cache=ocr_frame_cache,
        )
    else:
        res_info, res_by_zone = _extract_chunked(
            video_path,
            zones,
            cfg,
            info=info,
            global_spans=global_spans,
            global_first=global_first,
            global_last=global_last,
            total_steps=total_steps,
            modulo=modulo,
            chunks=chunks,
            on_cpu=on_cpu_hint,
            progress=progress,
            is_cancelled=is_cancelled,
            ocr_reuse_cache=ocr_reuse_cache,
            shared_pool=shared_pool,
            keep_pool_open=keep_pool_open or (use_fast_signs and not signs_cfg.get("_runner_fast_signs")),
            roi_cache=roi_cache,
            ocr_frame_cache=ocr_frame_cache,
        )
    if use_fast_signs and not signs_cfg.get("_runner_fast_signs") and not cfg.get("scan_only"):
        from qiroocr.extraction.sign_scanner import scan_signs_fast
        sign_pool = shared_pool if shared_pool is not None else create_ocr_pool(cfg, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache)
        try:
            res_by_zone[SIGN_ZONE] = scan_signs_fast(video_path, res_info, zones, cfg, sign_pool, progress, is_cancelled)
        finally:
            if shared_pool is None and hasattr(sign_pool, "close"):
                sign_pool.close()
    return res_info, res_by_zone


def _extract_chunked(
    video_path: str,
    zones: list[Zone],
    cfg: dict,
    info: VideoInfo,
    global_spans: list[tuple[int, int]],
    global_first: int,
    global_last: int,
    total_steps: int,
    modulo: int,
    chunks: int,
    on_cpu: bool = False,
    progress: ProgressCb | None = None,
    is_cancelled: CancelCb | None = None,
    ocr_reuse_cache=None,
    shared_pool=None,
    keep_pool_open: bool = False,
    roi_cache: RoiCache | None = None,
    ocr_frame_cache: dict | None = None,
) -> tuple[VideoInfo, dict[str, list[ExtractedSub]]]:
    span_len = max(1, global_last - global_first + 1)
    overlap = max(30, round(2.5 * info.fps))
    boundaries = [global_first + round(span_len * k / chunks) for k in range(chunks)]
    boundaries.append(global_last)

    chunk_specs: list[tuple[int, int, int, int]] = []
    for k in range(chunks):
        own_start = boundaries[k]
        own_end = boundaries[chunks] if k == chunks - 1 else max(own_start, boundaries[k + 1] - 1)
        ext_start = own_start if k == 0 else max(global_first, own_start - overlap)
        ext_end = own_end if k == chunks - 1 else min(global_last, own_end + overlap)
        rem = (ext_start - global_first) % modulo
        if rem:
            ext_start = max(global_first, ext_start - rem)
        chunk_specs.append((own_start, own_end, ext_start, ext_end))

    import threading
    from qiroocr.extraction import hardware

    owned_shared_pool = None
    if shared_pool is None and _can_share_gpu_pool(cfg, on_cpu) and OcrPool is _DEFAULT_OCR_POOL:
        if progress is not None:
            progress("prep", 0, total_steps, "Loading shared OCR model…")
        owned_shared_pool = create_ocr_pool(cfg, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache)
        try:
            for lang in sorted({(z.effective("lang", cfg) or "ch") for z in zones}):
                if is_cancelled and is_cancelled():
                    raise ExtractionCancelled()
                owned_shared_pool.get(lang)
        except BaseException:
            owned_shared_pool.close()
            raise
        shared_pool = owned_shared_pool

    perf = hardware.resolve_perf_profile(cfg)
    cpu_threads = max(1, hardware.detect_hardware().get("physical_cores", 4) // max(1, chunks)) if on_cpu else None
    prog_lock = threading.Lock()
    done_by_chunk = [0] * chunks
    started = time.time()

    def _run_one(chunk_idx: int, spec: tuple[int, int, int, int]):
        own_start, own_end, ext_start, ext_end = spec

        def _chunk_prog(phase: str, done: int, total: int, msg: str = "") -> None:
            if progress is None:
                return
            with prog_lock:
                if phase == "ocr":
                    done_by_chunk[chunk_idx] = max(done_by_chunk[chunk_idx], done)
                    agg = min(total_steps, sum(done_by_chunk))
                    progress("ocr", agg, total_steps, f"{chunks} chunks · {_eta(started, agg, total_steps)}")
                elif chunk_idx == 0:
                    progress(phase, 0, total_steps, msg)

        _, chunk_runs = _extract_single_pass(
            video_path,
            zones,
            cfg,
            info=info,
            progress=_chunk_prog,
            is_cancelled=is_cancelled,
            on_checkpoint=None,
            span_bounds=(ext_start, ext_end),
            anchor_first=global_first,
            ocr_reuse_cache=None,
            return_raw_runs=True,
            shared_pool=shared_pool,
            keep_pool_open=True if shared_pool is not None else False,
            intra_threads=cpu_threads,
            roi_cache=roi_cache,
            ocr_frame_cache=ocr_frame_cache,
        )
        return own_start, own_end, chunk_runs

    if progress is not None and shared_pool is None:
        progress("prep", 0, total_steps, f"Loading {chunks} parallel OCR workers…")

    prev_cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=chunks) as pool:
            futs = [pool.submit(_run_one, idx, sp) for idx, sp in enumerate(chunk_specs)]
            chunk_outputs = [fut.result() for fut in futs]
    finally:
        cv2.setNumThreads(prev_cv_threads)
        if owned_shared_pool is not None and not keep_pool_open:
            owned_shared_pool.close()

    combined = _resolve_runs(zones, cfg, info)
    by_zone_run = {r.zone.id: r for r in combined}
    for own_start, own_end, chunk_runs in chunk_outputs:
        for c_run in chunk_runs:
            target = by_zone_run.get(c_run.zone.id)
            if target is None:
                continue
            for pf in c_run.frames:
                if pf.end_index < own_start or pf.start_index > own_end:
                    continue
                pf.start_index = max(pf.start_index, own_start)
                pf.end_index = min(pf.end_index, own_end)
                target.frames.append(pf)
            for fidx, mval in c_run.mask_log.items():
                if own_start <= fidx <= own_end:
                    target.mask_log[fidx] = mval

    if progress is not None:
        progress("ocr", total_steps, total_steps, "")

    rows = _partial(combined, info.fps)
    for run in combined:
        if run.mask_log:
            for sub in rows.get(run.zone.id, []):
                if _clean_edges(run.mask_log, sub.frame_start, sub.frame_end):
                    sub.validation["mask_clean"] = True
    if info.timeline:
        for items in rows.values():
            for sub in items:
                info.timeline.apply(sub)
    return info, rows


_DEFAULT_OCR_POOL = OcrPool


def _materialize_crop(item, run: _ZoneRun, brightness_threshold) -> np.ndarray:
    """Convert a deferred FrameView into a BGR24 zone crop only when needed."""
    if hasattr(item, "crop_bgr"):
        crop = item.crop_bgr(run.x0, run.y0, run.x1, run.y1).copy()
        if brightness_threshold:
            crop = cv2.bitwise_and(crop, crop, mask=cv2.inRange(
                crop,
                (brightness_threshold, brightness_threshold, brightness_threshold),
                (255, 255, 255),
            ))
        return crop
    return item


def _extract_single_pass(
    video_path: str,
    zones: list[Zone],
    cfg: dict,
    info: VideoInfo | None = None,
    progress: ProgressCb | None = None,
    is_cancelled: CancelCb | None = None,
    on_checkpoint: CheckpointCb | None = None,
    checkpoint_every_s: float = 20.0,
    resume_from: int = -1,
    resume_subs: dict[str, list[ExtractedSub]] | None = None,
    ocr_reuse_cache=None,
    span_bounds: tuple[int, int] | None = None,
    anchor_first: int | None = None,
    return_raw_runs: bool = False,
    shared_pool=None,
    keep_pool_open: bool = False,
    intra_threads: int | None = None,
    roi_cache: RoiCache | None = None,
    ocr_frame_cache: dict | None = None,
):
    if info is None:
        info = probe(video_path, is_cancelled=is_cancelled) if is_cancelled else probe(video_path)
    if info.fps <= 0:
        raise ValueError("The video reports no FPS; frame timestamps cannot be mapped.")

    runs = _resolve_runs(zones, cfg, info)
    if not runs:
        raise ValueError("No valid zones to process.")

    def tick(phase: str, done: int, total: int, msg: str = "") -> None:
        if progress is not None:
            progress(phase, done, total, msg)

    def check_cancel() -> None:
        if is_cancelled is not None and is_cancelled():
            raise ExtractionCancelled()

    frames_to_skip = max(0, int(cfg.get("frames_to_skip", 0) or 0))
    modulo = frames_to_skip + 1
    similar_image_threshold = cfg.get("similar_image_threshold", 100)
    similar_pixel_threshold = cfg.get("similar_pixel_threshold", 25)
    brightness_threshold = cfg.get("brightness_threshold")
    for run in runs:
        run.change_detect = cfg.get("change_detect", "mask")
        run.reuse_kernels = cfg.get("speed_reuse_kernels", False)
        run.recheck_frames = max(1, int(cfg.get("recheck_frames", 12) or 12))
    signs_cfg = cfg.get("signs", {})
    inline_signs = bool(signs_cfg.get("enabled")) and not bool(signs_cfg.get("fast_scan", True))
    tracker = SignTracker(signs_cfg, (resume_subs or {}).get(SIGN_ZONE)) if inline_signs else None

    if span_bounds is not None:
        sb_lo, sb_hi = span_bounds
        clipped_runs = []
        for run in runs:
            c_spans = _clip_spans(run.spans, sb_lo, sb_hi)
            if c_spans:
                run.spans = c_spans
                clipped_runs.append(run)
        runs = clipped_runs
        if not runs:
            return (info, []) if return_raw_runs else (info, {z.id: [] for z in zones})

    def snapshot():
        rows = _partial(runs, info.fps, resume_subs)
        for run in runs:
            if run.mask_log:
                for sub in rows.get(run.zone.id, []):
                    if _clean_edges(run.mask_log, sub.frame_start, sub.frame_end):
                        sub.validation["mask_clean"] = True
        if tracker is not None:
            rows[SIGN_ZONE] = tracker.subs
        if info.timeline:
            for items in rows.values():
                for sub in items:
                    info.timeline.apply(sub)
        return rows

    global_spans = _merge_spans([s for r in runs for s in r.spans])
    global_first = global_spans[0][0] if anchor_first is None else anchor_first
    global_last = global_spans[-1][1]
    total_steps = sum(_steps_in(a, b, global_first, modulo) for a, b in global_spans)

    start_at = global_spans[0][0]
    done_before = 0
    if resume_from >= start_at:
        start_at = min(resume_from + 1, global_last + 1)
        done_before = sum(_steps_in(a, min(b, start_at - 1), global_first, modulo)
                          for a, b in global_spans if a < start_at)

    owns_pool = shared_pool is None
    if shared_pool is not None:
        pool = shared_pool
    else:
        tick("prep", 0, total_steps, "Loading OCR models…")
        pool = create_ocr_pool(cfg, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache, intra_threads=intra_threads)
        try:
            for lang in sorted({r.lang for r in runs}):
                check_cancel()
                pool.get(lang)
        except BaseException:
            if hasattr(pool, "close"):
                pool.close()
            raise

    tick("device", 0, total_steps, str(getattr(pool, "status", {})))
    status = getattr(pool, "status", None)
    on_cpu = isinstance(status, dict) and str(status.get("device", "")).startswith("cpu")
    for run in runs:
        empty_gpu = max(1, int(cfg.get("empty_probe_every_gpu", 25)))
        empty_cpu = max(1, int(cfg.get("empty_probe_every_cpu", 32)))
        run.empty_every = empty_cpu if on_cpu else empty_gpu
        run.on_cpu = on_cpu
    cap = AvCapture(video_path, is_cancelled=is_cancelled)
    if not cap.isOpened():
        if owns_pool and not keep_pool_open and hasattr(pool, "close"):
            pool.close()
        raise IOError(f"Could not open video: {video_path}")

    is_cuda = isinstance(status, dict) and (
        status.get("backend") == "onnx-cuda"
        or str(status.get("device", "")).startswith("gpu:cuda")
        or status.get("provider") == "CUDAExecutionProvider"
    )
    default_batch = 8 if on_cpu else (32 if is_cuda else 24)
    batch_size = max(1, int(cfg.get("batch_size", default_batch)))
    if not on_cpu and batch_size == 16 and _prepare_zone_frame is _DEFAULT_PREPARE_ZONE_FRAME and tracker is None:
        batch_size = 32 if is_cuda else 24
    # Each entry: [run, fidx, crop, backfill, is_empty_probe, skipped_after, known_had_text]
    pending_ocr: list[list] = []

    def _run_ocr_batch(lang: str, crops: list[np.ndarray]) -> list:
        if hasattr(pool, "batch"):
            rows = pool.batch(lang, crops)
        else:
            rows = [pool.get(lang).ocr(c)[0] for c in crops]
        if len(rows) != len(crops):
            raise ValueError("OCR backend returned an incomplete batch")
        return rows

    def _store_ocr_cache(run: _ZoneRun, fidx: int, raw_result) -> None:
        if ocr_frame_cache is None:
            return
        norm_rows = normalize_output([raw_result])[0]
        text = " ".join(row[1][0] for row in norm_rows)
        conf = min((row[1][1] for row in norm_rows), default=0.0)
        ocr_frame_cache[(run.zone.id, int(fidx))] = (text, float(conf))

    def _cache_roi(run: _ZoneRun, fidx: int, crop_img: np.ndarray | None) -> None:
        if roi_cache is not None and crop_img is not None and crop_img.size > 0:
            roi_cache.put(run.zone.id, fidx, crop_img)

    def _set_box_roi(run: _ZoneRun, predicted: PredictedFrames) -> None:
        if not predicted.lines:
            run.last_box_srect = None
            run.box_srect_from_ocr = False
            run.last_ocr_boxes = None
            return
        xs = [p[0] for line in predicted.lines for w in line for p in w.bounding_box]
        ys = [p[1] for line in predicted.lines for w in line for p in w.bounding_box]
        if not xs or not ys:
            run.last_box_srect = None
            run.box_srect_from_ocr = False
            run.last_ocr_boxes = None
            return
        zw = max(1, run.x1 - run.x0)
        zh = max(1, run.y1 - run.y0)
        line_boxes = []
        for line in predicted.lines:
            lxs = [p[0] for w in line for p in w.bounding_box]
            lys = [p[1] for w in line for p in w.bounding_box]
            if lxs and lys:
                lh = max(8.0, float(max(lys) - min(lys)))
                px = max(6, int(0.25 * lh))
                py = max(3, int(0.15 * lh))
                line_boxes.append((
                    max(0, int(min(lxs)) - px),
                    max(0, int(min(lys)) - py),
                    min(zw, int(max(lxs)) + px),
                    min(zh, int(max(lys)) + py),
                ))
        run.last_ocr_boxes = line_boxes or None
        sw = max(1, zw // 4)
        sh = max(1, zh // 4)
        sx0 = max(0, (int(min(xs)) - 16) // 4)
        sy0 = max(0, (int(min(ys)) - 12) // 4)
        sx1 = min(sw, (int(max(xs)) + 16 + 3) // 4)
        sy1 = min(sh, (int(max(ys)) + 12 + 3) // 4)
        run.last_box_srect = (sx0, sy0, sx1, sy1) if (sx1 > sx0 and sy1 > sy0) else None
        run.box_srect_from_ocr = run.last_box_srect is not None

    def _commit_ocr(run: _ZoneRun, fidx: int, result, backfill, skipped_after=None, is_empty_probe=False,
                    prefetched_brows=None, prefetched_srows=None) -> None:
        _store_ocr_cache(run, fidx, result)
        predicted = PredictedFrames(fidx, [result], run.conf, run.profile)
        previous = run.last_pred
        if backfill and predicted.lines and (previous is None or not previous.lines):
            if previous is not None and previous.end_index >= backfill[0][0]:
                previous.end_index = backfill[0][0] - 1
            if prefetched_brows is not None:
                brows = prefetched_brows
            else:
                bcrops = [_materialize_crop(item, run, brightness_threshold) for _, item in backfill]
                for (bidx, _), bc in zip(backfill, bcrops):
                    _cache_roi(run, bidx, bc)
                brows = _run_ocr_batch(run.lang, bcrops)
            for (bidx, _), brow in zip(backfill, brows):
                _store_ocr_cache(run, bidx, brow)
                bpred = PredictedFrames(bidx, [brow], run.conf, run.profile)
                if run.frames and run.frames[-1].end_index >= bidx and not run.frames[-1].lines:
                    run.frames[-1].end_index = bidx - 1
                run.frames.append(bpred)
        run.frames.append(predicted)
        run.last_pred = predicted
        run.last_has_text = bool(predicted.lines)
        if predicted.lines:
            run.pending_became_empty = False
        else:
            run.max_sub_mask_n = 0
        _set_box_roi(run, predicted)
        if is_empty_probe:
            if not predicted.lines:
                if skipped_after:
                    predicted.end_index = skipped_after[-1][0]
                    run.skipped = list(skipped_after[-16:])
                else:
                    run.skipped = []
            elif skipped_after:
                if prefetched_srows is not None:
                    srows = prefetched_srows
                else:
                    scrops = [_materialize_crop(item, run, brightness_threshold) for _, item in skipped_after]
                    for (sidx, _), sc in zip(skipped_after, scrops):
                        _cache_roi(run, sidx, sc)
                    srows = _run_ocr_batch(run.lang, scrops)
                for (sidx, _), srow in zip(skipped_after, srows):
                    _store_ocr_cache(run, sidx, srow)
                    spred = PredictedFrames(sidx, [srow], run.conf, run.profile)
                    run.frames.append(spred)
                    run.last_pred = spred
                    run.last_has_text = bool(spred.lines)
                    _set_box_roi(run, spred)
        elif skipped_after:
            if predicted.lines:
                predicted.end_index = skipped_after[-1][0]
            else:
                # If the input was not an empty probe (e.g. fade-out / white noise) and yielded empty,
                # frames skipped by identical mask were also empty: do not re-OCR all of them.
                predicted.end_index = skipped_after[-1][0]
                run.skipped = list(skipped_after[-16:])

    def _flush_pending() -> None:
        if not pending_ocr:
            return
        by_lang: dict[str, list[int]] = {}
        for pos, entry in enumerate(pending_ocr):
            by_lang.setdefault(entry[0].lang, []).append(pos)
        resolved = [None] * len(pending_ocr)
        for lang, pos_list in by_lang.items():
            for off in range(0, len(pos_list), batch_size):
                sub_pos = pos_list[off:off + batch_size]
                if on_cpu and hasattr(pool, "batch_known"):
                    known_idx = []
                    full_idx = []
                    for p in sub_pos:
                        kboxes = pending_ocr[p][7] if len(pending_ocr[p]) > 7 else None
                        if kboxes:
                            known_idx.append((p, kboxes))
                        else:
                            full_idx.append(p)
                    if known_idx:
                        krows = pool.batch_known(lang, [pending_ocr[p][2] for p, _ in known_idx], [kb for _, kb in known_idx])
                        for (p, _), kres in zip(known_idx, krows):
                            r_run = pending_ocr[p][0]
                            kpred = PredictedFrames(pending_ocr[p][1], [kres], r_run.conf, r_run.profile)
                            prev_txt = r_run.last_pred.text if r_run.last_pred else ""
                            prev_ns = "".join(prev_txt.split())
                            cur_ns = "".join(kpred.text.split())
                            same_text = bool(
                                cur_ns
                                and prev_ns
                                and (
                                    cur_ns == prev_ns
                                    or SequenceMatcher(None, cur_ns, prev_ns, autojunk=False).ratio() * 100.0 >= r_run.sim_threshold
                                )
                            )
                            if (
                                kpred.lines
                                and same_text
                                and min((w.confidence for ln in kpred.lines for w in ln), default=0.0) >= 0.90
                            ):
                                resolved[p] = kres
                            else:
                                full_idx.append(p)
                    if full_idx:
                        rows = _run_ocr_batch(lang, [pending_ocr[p][2] for p in full_idx])
                        for p, res in zip(full_idx, rows):
                            resolved[p] = res
                    continue
                crops = [pending_ocr[p][2] for p in sub_pos]
                rows = _run_ocr_batch(lang, crops)
                for p, res in zip(sub_pos, rows):
                    resolved[p] = res
        # Pre-batch ONLY boundary probes (backfill[-1], skipped_after[0]) first, then binary-search positive fades.
        probe_by_lang: dict[str, list[tuple[str, int, int, np.ndarray]]] = {}
        bf_results: dict[int, list] = {}
        sa_results: dict[int, list] = {}
        bf_active: dict[int, tuple[int, int, dict[int, object]]] = {}
        sa_active: dict[int, tuple[int, int, dict[int, object]]] = {}
        sim_last_has_lines: dict[int, bool] = {}
        for r in runs:
            sim_last_has_lines[id(r)] = bool(r.last_pred and r.last_pred.lines)
        for pos, entry in enumerate(pending_ocr):
            run, fidx, _, backfill, is_empty_probe, skipped_after = entry[:6]
            pred_tmp = PredictedFrames(fidx, [resolved[pos]], run.conf, run.profile)
            prev_had = sim_last_has_lines.get(id(run), False)
            if backfill and pred_tmp.lines and not prev_had:
                li = len(backfill) - 1
                bc = _materialize_crop(backfill[li][1], run, brightness_threshold)
                _cache_roi(run, backfill[li][0], bc)
                probe_by_lang.setdefault(run.lang, []).append(("bf", pos, li, bc))
            if is_empty_probe and pred_tmp.lines and skipped_after:
                sc = _materialize_crop(skipped_after[0][1], run, brightness_threshold)
                _cache_roi(run, skipped_after[0][0], sc)
                probe_by_lang.setdefault(run.lang, []).append(("sa", pos, 0, sc))
            sim_last_has_lines[id(run)] = bool(pred_tmp.lines)

        def _run_probe_round(items_by_lang: dict[str, list[tuple[str, int, int, np.ndarray]]]):
            for lang, ex_items in items_by_lang.items():
                for off in range(0, len(ex_items), batch_size):
                    chunk = ex_items[off:off + batch_size]
                    erows = _run_ocr_batch(lang, [it[3] for it in chunk])
                    for (kind, pos, ei, _), erow in zip(chunk, erows):
                        entry = pending_ocr[pos]
                        run = entry[0]
                        seq = entry[3] if kind == "bf" else entry[5]
                        fnum = seq[ei][0]
                        has_l = bool(PredictedFrames(fnum, [erow], run.conf, run.profile).lines)
                        if kind == "bf":
                            st = bf_active.get(pos)
                            if st is None:
                                if not has_l or len(seq) == 1:
                                    bf_results[pos] = [[] for _ in range(len(seq) - 1)] + ([erow] if ei == len(seq) - 1 else [[]])
                                    if ei != len(seq) - 1:
                                        bf_results[pos][ei] = erow
                                else:
                                    bf_active[pos] = [0, len(seq) - 1, {ei: erow}]
                            else:
                                st[2][ei] = erow
                                if has_l:
                                    st[1] = min(st[1], ei)
                                else:
                                    st[0] = max(st[0], ei + 1)
                        else:
                            st = sa_active.get(pos)
                            if st is None:
                                if not has_l or len(seq) == 1:
                                    sa_results[pos] = [erow] + [[] for _ in range(len(seq) - 1)]
                                else:
                                    sa_active[pos] = [0, len(seq) - 1, {ei: erow}]
                            else:
                                st[2][ei] = erow
                                if has_l:
                                    st[0] = max(st[0], ei)
                                else:
                                    st[1] = min(st[1], ei - 1)

        if probe_by_lang:
            _run_probe_round(probe_by_lang)
        while bf_active or sa_active:
            next_by_lang: dict[str, list[tuple[str, int, int, np.ndarray]]] = {}
            for pos, st in list(bf_active.items()):
                lo, hi, seen = st
                if lo >= hi:
                    seq = pending_ocr[pos][3]
                    first_res = seen.get(hi) or seen.get(len(seq) - 1) or []
                    bf_results[pos] = [
                        (seen.get(i) if i in seen else ([] if i < hi else first_res))
                        for i in range(len(seq))
                    ]
                    del bf_active[pos]
                    continue
                mid = (lo + hi) // 2
                if mid in seen:
                    run, seq = pending_ocr[pos][0], pending_ocr[pos][3]
                    if PredictedFrames(seq[mid][0], [seen[mid]], run.conf, run.profile).lines:
                        st[1] = mid
                    else:
                        st[0] = mid + 1
                    continue
                run, seq = pending_ocr[pos][0], pending_ocr[pos][3]
                bc = _materialize_crop(seq[mid][1], run, brightness_threshold)
                _cache_roi(run, seq[mid][0], bc)
                next_by_lang.setdefault(run.lang, []).append(("bf", pos, mid, bc))
            for pos, st in list(sa_active.items()):
                lo, hi, seen = st
                if lo >= hi:
                    seq = pending_ocr[pos][5]
                    last_res = seen.get(lo) or seen.get(0) or []
                    sa_results[pos] = [
                        (seen.get(i) if i in seen else (last_res if i <= lo else []))
                        for i in range(len(seq))
                    ]
                    del sa_active[pos]
                    continue
                mid = (lo + hi + 1) // 2
                if mid in seen:
                    run, seq = pending_ocr[pos][0], pending_ocr[pos][5]
                    if PredictedFrames(seq[mid][0], [seen[mid]], run.conf, run.profile).lines:
                        st[0] = mid
                    else:
                        st[1] = mid - 1
                    continue
                run, seq = pending_ocr[pos][0], pending_ocr[pos][5]
                sc = _materialize_crop(seq[mid][1], run, brightness_threshold)
                _cache_roi(run, seq[mid][0], sc)
                next_by_lang.setdefault(run.lang, []).append(("sa", pos, mid, sc))
            if next_by_lang:
                _run_probe_round(next_by_lang)
        for pos, entry in enumerate(pending_ocr):
            run, fidx, _, backfill, is_empty_probe, skipped_after = entry[:6]
            _commit_ocr(
                run, fidx, resolved[pos], backfill,
                skipped_after=skipped_after, is_empty_probe=is_empty_probe,
                prefetched_brows=bf_results.get(pos),
                prefetched_srows=sa_results.get(pos),
            )
        pending_ocr.clear()

    def _pending_entry_for(run: _ZoneRun) -> list | None:
        for entry in reversed(pending_ocr):
            if entry[0] is run:
                return entry
        return None

    try:
        done = done_before
        index = start_at - 1
        started = time.time()
        last_save = started
        can_stride2 = (
            modulo == 1
            and tracker is None
            and not brightness_threshold
            and len(runs) == 1
            and runs[0].change_detect == "mask"
            and runs[0].recheck_frames >= 8
            and total_steps >= 200
            and _prepare_zone_frame is _DEFAULT_PREPARE_ZONE_FRAME
        )

        for span_start, span_end in global_spans:
            if span_end < start_at:
                continue
            span_from = max(span_start, start_at)

            _flush_pending()
            for run in runs:
                run.prev_grey = None
                run.last_pred = None
                run.last_has_text = False
                run.pending_became_empty = False
                run.prev_mask = run.prev_mask_d = None
                run.last_box_srect = None
                run.box_srect_from_ocr = False
                run.last_ocr_small = None
                run.last_ocr_dil = None
                run.prev_faint_px = 0
                run.max_sub_mask_n = 0
                run.since_ocr = 0
                run.since_change = 99
                run.cache_after = 0
                run.skipped = []

            from qiroocr.extraction import hardware
            cap_val = 8 if cfg.get("speed_prefetch8", True) else hardware.resolve_perf_profile(cfg).get("prefetch_capacity", 4)
            feed = decoded_frames(cap, span_from, span_end, is_cancelled, capacity=cap_val, raw_view=(tracker is None))
            recent_views: deque[tuple[int, object]] = deque(maxlen=6)
            deferred: list[tuple[int, object]] = []

            def _process_one_frame(cur_idx: int, cur_frame) -> bool:
                nonlocal done
                transitioned = False
                frame_crops: list[tuple[_ZoneRun, np.ndarray, list | None, bool, bool]] = []
                for run in runs:
                    if not run.active_at(cur_idx) or cfg.get("scan_only"):
                        continue
                    pending_entry = _pending_entry_for(run)
                    flush_cb = _flush_pending if (pending_entry is not None and _prepare_zone_frame is not _DEFAULT_PREPARE_ZONE_FRAME) else None
                    if _prepare_zone_frame is _DEFAULT_PREPARE_ZONE_FRAME:
                        crop = _prepare_zone_frame(
                            run,
                            cur_frame,
                            cur_idx,
                            brightness_threshold,
                            similar_image_threshold,
                            similar_pixel_threshold,
                            on_read_last_pred=None,
                            pending_empty=pending_entry,
                        )
                    else:
                        if flush_cb is not None:
                            flush_cb()
                        crop = _prepare_zone_frame(
                            run,
                            cur_frame,
                            cur_idx,
                            brightness_threshold,
                            similar_image_threshold,
                            similar_pixel_threshold,
                        )
                    if getattr(run, "last_transition", False):
                        transitioned = True
                        if roi_cache is not None:
                            for r_idx, r_frame in recent_views:
                                if roi_cache.get(run.zone.id, r_idx) is None:
                                    _cache_roi(run, r_idx, _materialize_crop(r_frame, run, brightness_threshold))
                            run.cache_after = 3
                    elif roi_cache is not None and getattr(run, "cache_after", 0) > 0:
                        if roi_cache.get(run.zone.id, cur_idx) is None:
                            _cache_roi(run, cur_idx, crop if crop is not None else _materialize_crop(cur_frame, run, brightness_threshold))
                        run.cache_after -= 1

                    if crop is not None:
                        backfill = getattr(run, "candidate_backfill", None)
                        run.candidate_backfill = None
                        cur_n = getattr(run, "last_n", 0)
                        was_white_sub = getattr(run, "max_sub_mask_n", 0) >= 40
                        cur_faint = getattr(run, "prev_faint_px", 0)
                        if cur_n >= 12:
                            is_empty_probe = False
                            known_had_text = False
                        else:
                            prev_was_text = bool(
                                getattr(run, "last_has_text", False)
                                or (pending_entry is not None and not pending_entry[4])
                            )
                            if not prev_was_text or (was_white_sub and cur_faint < 24):
                                is_empty_probe = True
                                known_had_text = False
                            else:
                                is_empty_probe = False
                                known_had_text = True
                        if not is_empty_probe and (
                            getattr(run, "last_transition", False)
                            or backfill is not None
                            or not getattr(run, "last_has_text", False)
                            or (cur_idx - getattr(run, "_last_roi_cache_idx", -999)) >= 12
                        ):
                            _cache_roi(run, cur_idx, crop)
                            run._last_roi_cache_idx = cur_idx
                        frame_crops.append((run, crop, backfill, is_empty_probe, known_had_text,
                                            getattr(run, "recheck_known_boxes", None)))

                if frame_crops:
                    can_defer_all = (
                        batch_size > 1
                        and tracker is None
                        and all(
                            run.change_detect == "mask"
                            for run, _, _, _, _, _ in frame_crops
                        )
                    )
                    if can_defer_all:
                        for run, crop, backfill, is_empty_probe, known_had_text, rboxes in frame_crops:
                            pending_ocr.append([run, cur_idx, crop, backfill, is_empty_probe, [], known_had_text, rboxes])
                        if len(pending_ocr) >= batch_size:
                            _flush_pending()
                    else:
                        _flush_pending()
                        by_lang: dict[str, list[tuple[_ZoneRun, np.ndarray, list | None]]] = {}
                        for run, crop, backfill, _, _, _ in frame_crops:
                            by_lang.setdefault(run.lang, []).append((run, crop, backfill))
                        for lang, pending in by_lang.items():
                            for offset in range(0, len(pending), batch_size):
                                chunk = pending[offset:offset + batch_size]
                                rows = _run_ocr_batch(lang, [crop for _, crop, _ in chunk])
                                for (run, _, backfill), result in zip(chunk, rows):
                                    _commit_ocr(run, cur_idx, result, backfill)

                if tracker is not None and cur_idx % max(1, int(signs_cfg.get("scan_every_frames", 1))) == 0:
                    _flush_pending()
                    excluded = []
                    for run in runs:
                        if run.active_at(cur_idx):
                            recent = next((p for p in reversed(run.frames[-8:]) if p.lines and cur_idx - p.end_index <= 5), None)
                            if recent:
                                for line in recent.lines:
                                    for word in line:
                                        box = [[p[0] + run.x0, p[1] + run.y0] for p in word.bounding_box]
                                        excluded.append({"bounds": rect(box), "text": word.text})
                    rows = pool.get(cfg.get("lang", "ch")).ocr(cur_frame)[0]
                    tracker.process(cur_idx, rows, excluded, image=cur_frame)
                recent_views.append((cur_idx, cur_frame))
                return transitioned

            for index, frame in feed:
                if (index - global_first) % modulo != 0:
                    continue
                check_cancel()
                done += 1

                if can_stride2:
                    r0 = runs[0]
                    empty_period = getattr(r0, "empty_every", 20)
                    pending_r0 = _pending_entry_for(r0)
                    has_state_or_pending = (r0.last_pred is not None or pending_r0 is not None)
                    r0_n = getattr(r0, "last_n", 0)
                    r0_has_text = bool(getattr(r0, "last_has_text", False) and not getattr(r0, "pending_became_empty", False))
                    eff_recheck = 4 if (not r0_has_text and r0_n >= 40) else r0.recheck_frames
                    if getattr(r0, "on_cpu", False):
                        max_defer = 5 if (r0_n < 12 and getattr(r0, "since_change", 0) > 4) else (
                            3 if (r0_has_text and getattr(r0, "since_change", 0) > 4) else 2
                        )
                    else:
                        max_defer = 4 if (r0_n < 12 and getattr(r0, "since_change", 0) > 6 and (r0.x1 - r0.x0) >= 2000) else (
                            3 if (r0_n < 12 and getattr(r0, "since_change", 0) > 5) else 2
                        )
                    if len(deferred) < max_defer:
                        next_step = len(deferred) + 2
                        empty_mod_ok = True
                        if r0_n < 12:
                            base_es = getattr(r0, "empty_skips", 0)
                            empty_mod_ok = all((base_es + step) % empty_period != 0 for step in range(1, next_step + 1))
                        steady_now = (
                            r0.active_at(index)
                            and r0.prev_mask is not None
                            and has_state_or_pending
                            and getattr(r0, "since_change", 0) > 3
                            and getattr(r0, "last_diff", 1.0) <= 0.12
                            and getattr(r0, "cache_after", 0) == 0
                            and (r0.since_ocr + next_step) < eff_recheck
                            and empty_mod_ok
                            and (r0_has_text or r0_n < 40)
                        )
                        if steady_now:
                            deferred.append((index, frame))
                            continue
                        if deferred:
                            for def_idx, def_frame in deferred:
                                _process_one_frame(def_idx, def_frame)
                            deferred.clear()
                        _process_one_frame(index, frame)
                    else:
                        def_list = list(deferred)
                        deferred.clear()
                        replayed = False
                        if hasattr(frame, "luma") and r0.active_at(index):
                            pre_g = frame.luma(r0.x0, r0.y0, r0.x1, r0.y1)
                            small, dil = _fast_small_mask(pre_g)
                            prev_s, prev_d = r0.prev_mask, r0.prev_mask_d
                            n = int(small.sum())
                            pn = int(prev_s.sum())
                            eff_diff = float(((small & ~prev_d).sum() + (prev_s & ~dil).sum()) / max(n, pn, 1))
                            eff_n, eff_pn = n, pn
                            prev_empty = pn < 12
                            cur_empty = n < 12
                            box_srect = getattr(r0, "last_box_srect", None) if (getattr(r0, "last_has_text", False) and getattr(r0, "box_srect_from_ocr", False)) else None
                            if not cur_empty and not prev_empty and box_srect is not None:
                                sx0, sy0, sx1, sy1 = box_srect
                                bs = small[sy0:sy1, sx0:sx1]
                                pbs = prev_s[sy0:sy1, sx0:sx1]
                                bn, pbn = int(bs.sum()), int(pbs.sum())
                                if bn >= 12 and pbn >= 12:
                                    bd = dil[sy0:sy1, sx0:sx1]
                                    pbd = prev_d[sy0:sy1, sx0:sx1]
                                    b_new = int((bs & ~pbd).sum())
                                    b_diff = float((b_new + int((pbs & ~bd).sum())) / max(bn, pbn, 1))
                                    out_n, out_pn = n - bn, pn - pbn
                                    if out_n < 12 and out_pn < 12:
                                        eff_diff = b_diff
                                        eff_n, eff_pn = bn, pbn
                                    elif b_diff <= 0.12 and abs(bn - pbn) <= 0.05 * max(bn, pbn, 1) and (out_n - out_pn) < 60:
                                        full_new = int((small & ~prev_d).sum())
                                        full_lost = int((prev_s & ~dil).sum())
                                        out_diff = float((max(0, full_new - b_new) + max(0, full_lost - int((pbs & ~bd).sum()))) / max(out_n, out_pn, 1))
                                        if out_diff > 0.35 or (out_n < 24 and out_pn < 24):
                                            eff_diff = b_diff
                                            eff_n, eff_pn = bn, pbn
                            faint_jump = False
                            if cur_empty and prev_empty:
                                fpx = _fast_faint_px(pre_g)
                                pfpx = getattr(r0, "prev_faint_px", 0)
                                was_ws = getattr(r0, "max_sub_mask_n", 0) >= 40
                                if was_ws:
                                    r0.prev_faint_px = fpx
                                    if fpx < 24:
                                        r0.max_sub_mask_n = 0
                                else:
                                    faint_jump = fpx >= 24 and (pfpx < 24 or fpx > pfpx * 1.35)
                                    if not faint_jump:
                                        r0.prev_faint_px = fpx
                            if (
                                cur_empty == prev_empty
                                and not faint_jump
                                and eff_diff <= 0.12
                                and abs(eff_n - eff_pn) <= 0.05 * max(eff_n, eff_pn, 1)
                            ):
                                step_n = len(def_list) + 1
                                r0.prev_mask, r0.prev_mask_d = small, dil
                                r0.last_n, r0.last_diff = n, eff_diff
                                r0.since_change += step_n
                                r0.since_ocr += step_n
                                r0.last_transition = False
                                if not cur_empty:
                                    r0.max_sub_mask_n = max(getattr(r0, "max_sub_mask_n", 0), n)
                                else:
                                    r0.empty_skips = getattr(r0, "empty_skips", 0) + step_n
                                    r0.pending_became_empty = True
                                for d_idx, d_frame in def_list:
                                    r0.mask_log[d_idx] = (n, eff_diff)
                                r0.mask_log[index] = (n, eff_diff)
                                pending_e = _pending_entry_for(r0)
                                if pending_e is not None:
                                    pending_e[5].extend(def_list)
                                    pending_e[5].append((index, frame))
                                else:
                                    if r0.last_pred is not None:
                                        r0.last_pred.end_index = index
                                    if r0.last_pred is None or not r0.last_pred.lines:
                                        r0.skipped.extend(def_list)
                                        r0.skipped.append((index, frame))
                                        del r0.skipped[:-16]
                                for d_idx, d_frame in def_list:
                                    recent_views.append((d_idx, d_frame))
                                recent_views.append((index, frame))
                                replayed = True
                        if not replayed:
                            for def_idx, def_frame in def_list:
                                _process_one_frame(def_idx, def_frame)
                            _process_one_frame(index, frame)
                else:
                    _process_one_frame(index, frame)

                if done % 5 == 0 or done == total_steps:
                    tick("ocr", done, total_steps, _eta(started, done, total_steps))

                if on_checkpoint is not None and time.time() - last_save >= checkpoint_every_s:
                    if deferred:
                        for def_idx, def_frame in deferred:
                            _process_one_frame(def_idx, def_frame)
                        deferred.clear()
                    _flush_pending()
                    last_save = time.time()
                    on_checkpoint(snapshot(), index, global_first, total_steps)

            if deferred:
                for def_idx, def_frame in deferred:
                    _process_one_frame(def_idx, def_frame)
                deferred.clear()

        _flush_pending()
    except ExtractionCancelled:
        _flush_pending()
        if on_checkpoint is not None:
            on_checkpoint(snapshot(), index, global_first, total_steps)
        raise
    finally:
        if "feed" in locals():
            feed.close()
        cap.release()
        if owns_pool and not keep_pool_open and hasattr(pool, "close"):
            pool.close()

    tick("ocr", total_steps, total_steps, "")
    return (info, runs) if return_raw_runs else (info, snapshot())


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent frame spans so each frame is traversed at most once."""
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _steps_in(a: int, b: int, origin: int, modulo: int) -> int:
    """Count how many frames in [a, b] are processed with step ``modulo`` anchored at ``origin``."""
    if b < a:
        return 0
    first = a + ((origin - a) % modulo)
    if first > b:
        return 0
    return ((b - first) // modulo) + 1


def _partial(runs: list[_ZoneRun], fps: float,
             previous: dict[str, list[ExtractedSub]] | None = None) -> dict[str, list[ExtractedSub]]:
    """Group frames accumulated so far, prepending any lines from an earlier resumed run."""
    results: dict[str, list[ExtractedSub]] = {}
    for run in runs:
        cleaned_frames = _drop_off_axis(
            _drop_static_edge_badges(
                _dedup_line_echoes(_drop_overlay_rows(run.frames, fps)),
                fps,
            ),
            fps,
        )
        subs = _group(cleaned_frames, run.sim_threshold, fps)
        fresh = [_to_extracted(run.zone, s) for s in subs]
        earlier = list((previous or {}).get(run.zone.id, []))
        results[run.zone.id] = earlier + fresh
    return results


def _prepare_zone_frame(
    run,
    frame,
    index,
    brightness_threshold,
    similar_image_threshold,
    similar_pixel_threshold,
    on_read_last_pred=None,
    pending_empty=None,
):
    is_view = hasattr(frame, "luma") and hasattr(frame, "crop_bgr")
    if is_view:
        fh, fw = frame.shape[:2]
        if run.x1 <= run.x0 or run.y1 <= run.y0 or run.x0 >= fw or run.y0 >= fh:
            return
    else:
        crop = frame[run.y0:run.y1, run.x0:run.x1]
        if crop.size == 0:
            return

    if brightness_threshold:
        if is_view:
            crop = frame.crop_bgr(run.x0, run.y0, run.x1, run.y1)
        crop = cv2.bitwise_and(crop, crop, mask=cv2.inRange(
            crop,
            (brightness_threshold, brightness_threshold, brightness_threshold),
            (255, 255, 255),
        ))
        grey_override = None
    elif is_view:
        grey_override = frame.luma(run.x0, run.y0, run.x1, run.y1)
        crop = None
    else:
        grey_override = None

    if getattr(run, "change_detect", "pixels") == "mask":
        pending_is_empty = bool(pending_empty is not None and pending_empty[4])
        pending_known_had_text = bool(pending_empty is not None and len(pending_empty) > 6 and pending_empty[6])
        pending_has_text_probe = bool(pending_empty is not None and not pending_is_empty and not pending_known_had_text)
        run.last_transition = False
        run.last_had_pending_text = False
        skip = _same_text(
            run,
            crop,
            on_read_last_pred=None if (pending_empty is not None and (pending_is_empty or pending_known_had_text or pending_has_text_probe)) else on_read_last_pred,
            grey=grey_override,
            defer_empty=pending_is_empty,
            pending_known_had_text=pending_known_had_text,
            has_pending_text=pending_has_text_probe,
        )
        run.mask_log[index] = (getattr(run, "last_n", 0), getattr(run, "last_diff", 1.0))
        if skip is True:
            if pending_empty is not None:
                pending_empty[5].append((index, frame if is_view else crop.copy()))
                run.since_ocr += 1
                return
            if on_read_last_pred is not None:
                on_read_last_pred()
            if run.last_pred is not None:
                run.last_pred.end_index = index
            run.since_ocr += 1
            if run.last_pred is None or not run.last_pred.lines:
                run.skipped.append((index, frame if is_view else crop.copy()))
                del run.skipped[:-16]
            return
        if skip is False:
            run.since_ocr = 0
            if getattr(run, "prev_mask", None) is not None:
                run.last_ocr_small = run.prev_mask
                run.last_ocr_dil = run.prev_mask_d
            if pending_is_empty and getattr(run, "last_n", 0) >= 12:
                # Forward skipped_after directly from the pending empty probe without breaking the batch!
                if pending_empty[5]:
                    run.candidate_backfill = list(pending_empty[5][-16:])
            elif pending_empty is None and run.skipped and (run.last_pred is None or not run.last_pred.lines):
                run.candidate_backfill = list(run.skipped)   # evaluated only if this frame has text
            run.skipped = []
            return frame.crop_bgr(run.x0, run.y0, run.x1, run.y1).copy() if (is_view and crop is None) else crop
        # skip is None: no white outlined text, yet the last reading had text -> the text may not
        # be white; fall back to standard pixel comparison.
        if pending_empty is not None and not pending_is_empty:
            run.last_had_pending_text = True
        elif on_read_last_pred is not None:
            on_read_last_pred()
        if is_view and crop is None:
            crop = frame.crop_bgr(run.x0, run.y0, run.x1, run.y1).copy()
        if similar_image_threshold:
            grey = grey_override if grey_override is not None else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if run.prev_grey is not None:
                _, absdiff = cv2.threshold(
                    cv2.absdiff(run.prev_grey, grey), similar_pixel_threshold, 255,
                    cv2.THRESH_BINARY,
                )
                if np.count_nonzero(absdiff) < similar_image_threshold:
                    if pending_empty is not None:
                        pending_empty[5].append((index, frame if is_view else crop.copy()))
                        run.prev_grey = grey
                        return
                    if run.last_pred is not None:
                        run.last_pred.end_index = index
                    run.prev_grey = grey
                    return
            run.prev_grey = grey
        return crop

    if on_read_last_pred is not None:
        on_read_last_pred()
    if is_view and crop is None:
        crop = frame.crop_bgr(run.x0, run.y0, run.x1, run.y1).copy()
    if similar_image_threshold:
        grey = grey_override if grey_override is not None else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if run.prev_grey is not None:
            _, absdiff = cv2.threshold(
                cv2.absdiff(run.prev_grey, grey), similar_pixel_threshold, 255,
                cv2.THRESH_BINARY,
            )
            if np.count_nonzero(absdiff) < similar_image_threshold:
                # Visually identical to the previous frame: extend the current line instead
                # of re-running OCR (the core time-saving optimization).
                if run.last_pred is not None:
                    run.last_pred.end_index = index
                run.prev_grey = grey
                return
        run.prev_grey = grey

    return crop


_MASK_KERNEL = np.ones((7, 7), np.uint8)
_DILATE_KERNEL = np.ones((3, 3), np.uint8)
_FAINT_KERNEL = np.ones((5, 5), np.uint8)
_DEFAULT_PREPARE_ZONE_FRAME = _prepare_zone_frame


def _text_mask_u8(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast uint8 (0/255) version of _text_mask avoiding bool<->uint8 conversions."""
    eroded = cv2.erode(gray, kernel)
    _, dark = cv2.threshold(eroded, 69, 255, cv2.THRESH_BINARY_INV)
    outline = cv2.dilate(dark, kernel)
    _, lit = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_and(lit, outline)


def _text_mask(gray: np.ndarray, reuse_kernels=False) -> np.ndarray:
    """Detect white text with dark outline (standard hardcoded-subtitle style)."""
    kernel = _MASK_KERNEL if reuse_kernels else np.ones((7, 7), np.uint8)
    return _text_mask_u8(gray, kernel) > 0


def _fast_small_mask(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (small, dil), downsampling 4K regions by 2x before morphology."""
    h, w = grey.shape
    if h > 140 or w > 1600:
        g_scan = grey[::2, ::2]
        m_u8 = _text_mask_u8(g_scan, _FAINT_KERNEL)
    else:
        m_u8 = _text_mask_u8(grey, _MASK_KERNEL)
    small = cv2.resize(m_u8, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA) > 0
    dil = cv2.dilate(small.astype(np.uint8), _DILATE_KERNEL) > 0
    return small, dil


def _fast_faint_px(grey: np.ndarray) -> int:
    """Detect faint or colored text via local contrast + soft outline without false positives on bright backgrounds."""
    h, w = grey.shape
    if h > 140 or w > 1600:
        gs = grey[::2, ::2]
        er = cv2.erode(gs, _DILATE_KERNEL)
        local_hi = cv2.subtract(gs, cv2.blur(gs, (7, 7))) > 36
        cand = (gs > 160) & (er < 115) & local_hi
        return int(cand[::2, ::2].sum())
    er = cv2.erode(grey, _FAINT_KERNEL)
    local_hi = cv2.subtract(grey, cv2.blur(grey, (9, 9))) > 36
    cand = (grey > 160) & (er < 115) & local_hi
    return int(cand[::4, ::4].sum())


def _same_text(run, crop, change=0.3, min_pixels=12, on_read_last_pred=None, grey=None,
               defer_empty=False, pending_known_had_text=False, has_pending_text=False):
    """Return whether the zone text matches the previous frame.

    True = unchanged text (or empty when the previous reading was also empty) -> skip OCR.
    False = changed, or periodic recheck is due -> run OCR.
    None = no white text detected, yet the previous reading had text -> fall back to pixel diff.
    Compares only the text mask so background motion does not trigger redundant OCR.
    """
    if grey is None:
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small, dil = _fast_small_mask(grey)
    prev, prev_d = run.prev_mask, run.prev_mask_d
    run.prev_mask, run.prev_mask_d = small, dil
    n = int(small.sum())
    run.last_n, run.last_diff = n, 1.0
    run.since_change = getattr(run, "since_change", 99) + 1
    if prev is None or (run.last_pred is None and not has_pending_text):
        if on_read_last_pred is not None:
            on_read_last_pred()
        if n >= min_pixels:
            run.max_sub_mask_n = max(getattr(run, "max_sub_mask_n", 0), n)
        run.since_change = 0
        run.last_transition = True
        return False
    pn = int(prev.sum())
    new_px_full = int((small & ~prev_d).sum())
    lost_px_full = int((prev & ~dil).sum())
    diff = float((new_px_full + lost_px_full) / max(n, pn, 1))
    run.last_diff = diff
    if n < min_pixels and pn < min_pixels:
        run.pending_became_empty = True
        faint_px = _fast_faint_px(grey)
        prev_faint_px = getattr(run, "prev_faint_px", 0)
        run.prev_faint_px = faint_px
        was_white_sub = getattr(run, "max_sub_mask_n", 0) >= 40
        if was_white_sub:
            # While a white subtitle fades out below threshold 200, its decaying faint pixels are
            # not a new colored caption; wait until the fade completes.
            faint_jump = False
            if faint_px < min_pixels * 2:
                run.max_sub_mask_n = 0
        else:
            faint_jump = faint_px >= min_pixels * 2 and (
                prev_faint_px < min_pixels * 2
                or faint_px > prev_faint_px * 1.35
            )
        if defer_empty or (pending_known_had_text and was_white_sub and not faint_jump):
            if faint_jump:
                run.last_transition = True
                return False
            run.empty_skips = getattr(run, "empty_skips", 0) + 1
            return run.empty_skips % getattr(run, "empty_every", 5) != 0
        if pending_known_had_text:
            run.last_transition = True
            return None
        if has_pending_text:
            run.max_sub_mask_n = 0
            run.last_transition = True
            return False
        if on_read_last_pred is not None:
            on_read_last_pred()
        had_text = bool(run.last_pred.lines)
        if had_text:
            if was_white_sub and not faint_jump:
                run.empty_skips = getattr(run, "empty_skips", 0) + 1
                return run.empty_skips % getattr(run, "empty_every", 5) != 0
            run.last_transition = True
            return None
        run.max_sub_mask_n = 0
        if faint_jump:
            run.last_transition = True
            return False
        run.empty_skips = getattr(run, "empty_skips", 0) + 1
        return run.empty_skips % getattr(run, "empty_every", 5) != 0
    run.prev_faint_px = 0
    run.empty_skips = 0
    if n >= min_pixels:
        run.max_sub_mask_n = max(getattr(run, "max_sub_mask_n", 0), n)
    if (n < min_pixels) != (pn < min_pixels):
        run.since_change = 0
        run.last_transition = True
        return False

    # If we know the current text bounding box, evaluate stability inside that box so bright
    # objects moving in the margins do not trigger pointless re-reads.
    confirmed_text = bool(
        (getattr(run, "last_has_text", False) or (run.last_pred and run.last_pred.lines))
        and not getattr(run, "pending_became_empty", False)
    )
    has_text = has_pending_text or confirmed_text
    box_srect = getattr(run, "last_box_srect", None) if confirmed_text else None
    if (box_srect is None or (run.since_change == 3 and not getattr(run, "box_srect_from_ocr", False))) and confirmed_text:
        ocr_s = getattr(run, "last_ocr_small", None)
        if ocr_s is not None and ocr_s.shape == small.shape:
            static = small & ocr_s
            cols = np.flatnonzero(static.sum(axis=0) >= 2)
            rows = np.flatnonzero(static.sum(axis=1) >= 2)
            if cols.size and rows.size and int(static.sum()) >= 60:
                sh, sw = small.shape
                box_srect = (
                    max(0, int(cols[0]) - 4),
                    max(0, int(rows[0]) - 3),
                    min(sw, int(cols[-1]) + 5),
                    min(sh, int(rows[-1]) + 4),
                )
                run.last_box_srect = box_srect
                run.box_srect_from_ocr = False
    eff_diff = diff
    eff_n, eff_pn = n, pn
    eff_new_px = new_px_full
    extra_static_out = False
    in_ocr_box = False
    raw_box_jump = False
    if box_srect is not None and confirmed_text:
        sx0, sy0, sx1, sy1 = box_srect
        bs = small[sy0:sy1, sx0:sx1]
        pbs = prev[sy0:sy1, sx0:sx1]
        bn, pbn = int(bs.sum()), int(pbs.sum())
        if bn >= min_pixels and pbn >= min_pixels:
            bd = dil[sy0:sy1, sx0:sx1]
            pbd = prev_d[sy0:sy1, sx0:sx1]
            b_new = int((bs & ~pbd).sum())
            b_lost = int((pbs & ~bd).sum())
            b_diff = float((b_new + b_lost) / max(bn, pbn, 1))
            if run.since_change >= 6 and getattr(run, "box_srect_from_ocr", False):
                raw_box_jump = int(np.count_nonzero(bs ^ pbs)) > 0.45 * max(bn, pbn, 1)
            out_n = n - bn
            out_pn = pn - pbn
            if out_n < min_pixels and out_pn < min_pixels:
                eff_new_px = b_new
                eff_diff = b_diff
                eff_n, eff_pn = bn, pbn
                run.last_diff = eff_diff
                in_ocr_box = getattr(run, "box_srect_from_ocr", False)
            elif b_diff <= 0.20 and abs(bn - pbn) <= 0.15 * max(bn, pbn, 1) and (out_n - out_pn) < 60:
                out_diff = float((max(0, new_px_full - b_new) + max(0, lost_px_full - b_lost)) / max(out_n, out_pn, 1))
                if out_diff > 0.20 or (out_n < min_pixels * 2 and out_pn < min_pixels * 2):
                    # Moving background outside the box while the interior text stays stable.
                    eff_new_px = b_new
                    eff_diff = b_diff
                    eff_n, eff_pn = bn, pbn
                    run.last_diff = eff_diff
                    in_ocr_box = getattr(run, "box_srect_from_ocr", False)
                else:
                    # Genuine static new content outside the box: compare against last OCR.
                    ocr_d = getattr(run, "last_ocr_dil", None)
                    if ocr_d is not None and out_n >= min_pixels * 3 and run.since_ocr >= 2:
                        extra_static_out = int((small & ~ocr_d).sum()) >= min_pixels * 3
                        if extra_static_out and not getattr(run, "box_srect_from_ocr", False):
                            run.last_box_srect = None
        elif not getattr(run, "box_srect_from_ocr", True):
            run.last_box_srect = None

    run.recheck_known_boxes = None
    recheck = run.recheck_frames
    if not confirmed_text and n >= 40:
        # Clear white text mask that did not pass the confidence threshold yet: retry soon.
        recheck = min(recheck, 4)
    elif recheck >= 12 and in_ocr_box and eff_diff < 0.03 and abs(eff_n - eff_pn) <= 0.02 * max(eff_n, eff_pn, 1):
        recheck = recheck * (3 if getattr(run, "on_cpu", False) else 2)
    eff_change = 0.235 if (in_ocr_box and run.since_change >= 6) else change
    if extra_static_out or raw_box_jump or eff_diff > eff_change:
        run.since_change = 0
        run.last_transition = True
        return False

    # Tiny moving glints over an empty background (e.g. 12..55 px changing every frame):
    # avoid running OCR each frame unless they stabilize (since_change == 2) or grow (>= 60 px).
    if not has_text and n < 60 and pn >= min_pixels and eff_diff > 0.45 and run.since_ocr < getattr(run, "empty_every", 10):
        return True
    # Re-read once stabilized after a change (frame 3) without wasting OCR on frames 1 and 2.
    if run.since_change == 3:
        if getattr(run, "on_cpu", False) and in_ocr_box and eff_diff < 0.06 and getattr(run, "last_ocr_boxes", None):
            run.recheck_known_boxes = run.last_ocr_boxes
        return False
    # Fade-in transitions: if mask area grows sharply, re-read at most every 3 frames.
    area_thr = 0.12 if box_srect is not None else 0.08
    if eff_n > eff_pn and (eff_n - eff_pn) > area_thr * eff_n and run.since_ocr >= 2:
        return False
    # Periodic re-read: when the in-box mask is nearly identical, widen interval 3x.
    if run.since_ocr + 1 >= recheck:
        if (
            getattr(run, "on_cpu", False)
            and in_ocr_box
            and eff_diff < 0.08
            and getattr(run, "last_ocr_boxes", None)
        ):
            run.recheck_known_boxes = run.last_ocr_boxes
        return False
    return True


def _clean_edges(log, start, end, min_pixels=12):
    """Return whether both boundaries are crisp transitions according to the text mask.

    When true, start and end frames are already exact and frame-by-frame boundary review is
    unnecessary. Fades (where mask area grows or shrinks) never count as clean.
    """
    def stable(i):
        a, b = log.get(i), log.get(i + 1)
        return a is not None and b is not None and a[0] >= min_pixels and b[0] >= min_pixels \
            and abs(a[0] - b[0]) <= 0.05 * max(a[0], b[0]) and b[1] <= 0.3
    before, first = log.get(start - 1), log.get(start)
    after, last = log.get(end + 1), log.get(end)
    if None in (before, first, after, last) or end - start < 4:
        return False
    clean_start = (before[0] < min_pixels or first[1] > 0.6) and stable(start) and stable(start + 1)
    clean_end = (after[0] < min_pixels or after[1] > 0.6) and stable(end - 1) and stable(end - 2)
    return clean_start and clean_end


def _process_zone_frame(run, frame, index, brightness_threshold, similar_image_threshold, similar_pixel_threshold, pool):
    crop=_prepare_zone_frame(run,frame,index,brightness_threshold,similar_image_threshold,similar_pixel_threshold)
    if crop is None: return
    predicted=PredictedFrames(index,pool.get(run.lang).ocr(crop),run.conf,run.profile)
    run.frames.append(predicted)
    run.last_pred=predicted


OVERLAY_MIN_CHARS = 6      # a fixed banner is long; an isolated speaker prefix does not count
OVERLAY_MIN_S = 8.0        # must persist in the zone for at least this duration...
OVERLAY_PARTNERS = 3       # ...and alongside at least three distinct dialogue lines


def _drop_overlay_rows(frames: list[PredictedFrames], fps: float) -> list[PredictedFrames]:
    """Strip fixed overlay banners appearing alongside multiple distinct dialogues (copyrights, watermarks).

    In some broadcasts a persistent banner stays inside the top of the subtitle zone for ~20s
    alongside changing dialogues. Each OCR read produces two lines and the longer static banner
    dominates fuzzy similarity, falsely merging consecutive dialogue lines. Any line repeating across
    >=3 distinct dialogue partners over >=8s is stripped from those frames (frames containing only
    the banner become empty). Two-line dialogue changes both lines together and is unaffected.
    Returns copies of modified frames without mutating the originals.
    """
    from difflib import SequenceMatcher
    from qiroocr.extraction.postprocess import fold

    def rows(frame):
        return [fold("".join(w.text for w in line).replace(" ", "")) for line in frame.lines]

    def similar(a, b):
        return (abs(len(a) - len(b)) <= 0.3 * max(len(a), len(b))
                and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.8)

    def distinct(texts):
        reps: list[str] = []
        for text in texts:
            if text and not any(similar(text, r) for r in reps):
                reps.append(text)
        return reps

    seen: dict[str, list[tuple[PredictedFrames, str]]] = {}    # row -> [(frame, remaining rows)]
    for frame in frames:
        if len(frame.lines) < 2:
            continue
        texts = rows(frame)
        for i, text in enumerate(texts):
            if len(text) >= OVERLAY_MIN_CHARS:
                seen.setdefault(text, []).append((frame, "".join(t for j, t in enumerate(texts) if j != i)))
    # Cheap candidates: exact readings already paired with at least two distinct companions.
    candidates = [t for t, uses in seen.items() if len(distinct(sorted({p for _, p in uses}))) >= 2]
    if not candidates:
        return frames
    overlays = []
    for rep in distinct(sorted(candidates, key=lambda t: (-len(seen[t]), t))):
        uses = [u for text, items in seen.items() if similar(text, rep) for u in items]
        first = min(f.start_index for f, _ in uses)
        last = max(f.end_index for f, _ in uses)
        if (len(distinct(sorted({p for _, p in uses}))) >= OVERLAY_PARTNERS
                and (last - first + 1) / fps >= OVERLAY_MIN_S):
            overlays.append((rep, first, last))
    if not overlays:
        return frames
    margin = round(OVERLAY_MIN_S * fps)
    out: list[PredictedFrames] = []
    for frame in frames:
        reps = [rep for rep, a, b in overlays if a - margin <= frame.start_index <= b + margin]
        if not reps or not frame.lines:
            out.append(frame)
            continue
        keep = [line for line, text in zip(frame.lines, rows(frame)) if not any(similar(text, r) for r in reps)]
        out.append(frame if len(keep) == len(frame.lines) else _with_lines(frame, keep))
    return out


def _with_lines(frame: PredictedFrames, lines: list) -> PredictedFrames:
    """Copy a frame with updated lines (zero lines marks an empty separator frame)."""
    clone = copy.copy(frame)
    clone.lines = lines
    words = [w for line in lines for w in line]
    clone.confidence = sum(w.confidence for w in words) / len(words) if words else 100
    clone.text = "\n".join(" ".join(w.text for w in line) for line in lines)
    return clone


def _dedup_line_echoes(frames: list[PredictedFrames]) -> list[PredictedFrames]:
    """Suppress horizontally overlapping duplicate echoes in a sentence (prefix, suffix, or sub-box)."""
    from difflib import SequenceMatcher
    from qiroocr.extraction.postprocess import fold

    def word_box(w):
        xs = [p[0] for p in w.bounding_box]
        return min(xs), max(xs)

    def is_echo(cf: str, cx0: float, cx1: float, cur_i: int,
                of: str, ox0: float, ox1: float, other_i: int) -> bool:
        if not (1 <= len(cf) <= 4):
            return False
        cw = max(1.0, cx1 - cx0)
        ow = max(1.0, ox1 - ox0)
        ov_x = min(ox1, cx1) - max(ox0, cx0)
        if ov_x <= 0.25 * min(ow, cw):
            return False
        if len(of) < len(cf):
            return False
        if len(of) == len(cf) and not (ov_x >= 0.75 * min(ow, cw) and cur_i > other_i and of == cf):
            return False
        return (
            of.endswith(cf)
            or of.startswith(cf)
            or (ov_x >= 0.75 * cw and cf in of)
            or (
                ov_x >= 0.40 * min(ow, cw)
                and len(cf) >= 2
                and (
                    SequenceMatcher(None, of[-len(cf):], cf, autojunk=False).ratio() >= 0.50
                    or SequenceMatcher(None, of[:len(cf)], cf, autojunk=False).ratio() >= 0.50
                )
            )
        )

    out: list[PredictedFrames] = []
    for frame in frames:
        if not frame.lines:
            out.append(frame)
            continue
        changed = False
        new_lines = []
        for line in frame.lines:
            if len(line) < 2:
                new_lines.append(line)
                continue
            ordered = sorted(line, key=lambda w: word_box(w)[0])
            meta = [(w, *word_box(w), fold("".join(w.text.split()))) for w in ordered]
            kept = []
            for i, (cur, cx0, cx1, cf) in enumerate(meta):
                drop = any(
                    is_echo(cf, cx0, cx1, i, of, ox0, ox1, j)
                    for j, (_other, ox0, ox1, of) in enumerate(meta)
                    if j != i
                )
                if drop:
                    changed = True
                else:
                    kept.append(cur)
            if kept:
                new_lines.append(kept)
        out.append(_with_lines(frame, new_lines) if changed else frame)
    return out


def _drop_static_edge_badges(frames: list[PredictedFrames], fps: float) -> list[PredictedFrames]:
    """Remove static corner/edge badges (e.g. recap labels) appearing alongside distinct dialogues, even above 5% of frames."""
    from difflib import SequenceMatcher
    from qiroocr.extraction.postprocess import fold

    if not frames:
        return frames
    fps = fps or 25.0
    extents: dict[int, tuple[float, float, float, float]] = {}

    def extent(word):
        got = extents.get(id(word))
        if got is None:
            xs = [p[0] for p in word.bounding_box]
            ys = [p[1] for p in word.bounding_box]
            got = extents[id(word)] = (min(xs), min(ys), max(xs), max(ys))
        return got

    def weighted_median(vals_w: list[tuple[float, int]]) -> float:
        vals_w.sort(key=lambda item: item[0])
        total = sum(w for _, w in vals_w)
        acc = 0
        for val, w in vals_w:
            acc += w
            if acc * 2 >= total:
                return val
        return vals_w[-1][0]

    h_vals, cx_vals, cy_vals = [], [], []
    total_w = 0
    for f in frames:
        w = max(1, min(50, f.end_index - f.start_index + 1))
        for line in f.lines:
            if not line:
                continue
            bx = [extent(wd) for wd in line]
            x0, y0 = min(b[0] for b in bx), min(b[1] for b in bx)
            x1, y1 = max(b[2] for b in bx), max(b[3] for b in bx)
            h_vals.append((max(1.0, y1 - y0), w))
            cx_vals.append(((x0 + x1) * 0.5, w))
            cy_vals.append(((y0 + y1) * 0.5, w))
            total_w += w
    if total_w < 50 or not h_vals:
        return frames

    med_h = max(8.0, weighted_median(h_vals))
    axis_x = weighted_median(cx_vals)
    med_y = weighted_median(cy_vals)
    on_axis = lambda gx0, gx1: gx0 <= axis_x + 1.5 * med_h and gx1 >= axis_x - 1.5 * med_h

    def split_line(line):
        ordered = sorted(line, key=lambda wd: extent(wd)[0])
        groups = [[ordered[0]]]
        for wd in ordered[1:]:
            prev_x1 = max(extent(p)[2] for p in groups[-1])
            prev_cy = sum((extent(p)[1] + extent(p)[3]) * 0.5 for p in groups[-1]) / len(groups[-1])
            wx0, wy0, wx1, wy1 = extent(wd)
            w_cy = (wy0 + wy1) * 0.5
            if (wx0 - prev_x1) > 1.8 * med_h or abs(w_cy - prev_cy) > 0.6 * med_h:
                groups.append([wd])
            else:
                groups[-1].append(wd)
        res = []
        for g in groups:
            bx = [extent(wd) for wd in g]
            gx0, gy0 = min(b[0] for b in bx), min(b[1] for b in bx)
            gx1, gy1 = max(b[2] for b in bx), max(b[3] for b in bx)
            tf = fold("".join(wd.text for wd in g).replace(" ", ""))
            res.append((g, gx0, gy0, gx1, gy1, tf))
        return res

    # Track short groups off-axis or off the vertical baseline along with their companion text.
    occ: dict[str, list[tuple[int, int, float, float, str]]] = {}
    parsed_frames: list[list[list[tuple]]] = []
    for f in frames:
        line_groups = [split_line(line) for line in f.lines if line]
        parsed_frames.append(line_groups)
        all_g = [g for lg in line_groups for g in lg]
        if not all_g:
            continue
        centered_text = "".join(g[5] for g in all_g if g[5] and on_axis(g[1], g[3]))
        for _g, gx0, gy0, gx1, gy1, tf in all_g:
            if not (1 <= len(tf) <= 8):
                continue
            cx = (gx0 + gx1) * 0.5
            cy = (gy0 + gy1) * 0.5
            is_edge = (not on_axis(gx0, gx1)) or (abs(cy - med_y) > 0.65 * med_h)
            if not is_edge:
                continue
            partner = centered_text if centered_text and centered_text != tf else "".join(
                og[5] for og in all_g if og[5] and og[5] != tf
            )
            occ.setdefault(tf, []).append((f.start_index, f.end_index, cx, cy, partner))

    if not occ:
        return frames

    tol_xy = max(18.0, 1.5 * med_h)
    badges: list[tuple[str, float, float]] = []
    for tf, hits in occ.items():
        if len(hits) < 3:
            continue
        # Cluster by static position (a corner badge does not wander across the frame).
        clusters: list[list[tuple[int, int, float, float, str]]] = []
        for item in hits:
            placed = False
            for cl in clusters:
                mx = sum(h[2] for h in cl) / len(cl)
                my = sum(h[3] for h in cl) / len(cl)
                if abs(item[2] - mx) <= tol_xy and abs(item[3] - my) <= tol_xy:
                    cl.append(item)
                    placed = True
                    break
            if not placed:
                clusters.append([item])
        for cl in clusters:
            partners = {h[4] for h in cl if h[4]}
            span_s = (max(h[1] for h in cl) - min(h[0] for h in cl) + 1) / fps
            if len(partners) >= 3 and (span_s >= 4.0 or len(cl) >= 5):
                mx = sum(h[2] for h in cl) / len(cl)
                my = sum(h[3] for h in cl) / len(cl)
                badges.append((tf, mx, my))

    if not badges:
        return frames

    def is_badge(tf: str, gx0: float, gy0: float, gx1: float, gy1: float) -> bool:
        if not tf or len(tf) > 8:
            return False
        cx = (gx0 + gx1) * 0.5
        cy = (gy0 + gy1) * 0.5
        for btf, bx, by in badges:
            if abs(cx - bx) <= tol_xy and abs(cy - by) <= tol_xy:
                if tf == btf or (len(tf) >= 2 and len(btf) >= 2 and SequenceMatcher(None, tf, btf, autojunk=False).ratio() >= 0.8):
                    return True
        return False

    out: list[PredictedFrames] = []
    for f, line_groups in zip(frames, parsed_frames):
        if not line_groups:
            out.append(f)
            continue
        new_lines = []
        changed = False
        for lg in line_groups:
            kept_words = []
            for words, gx0, gy0, gx1, gy1, tf in lg:
                if is_badge(tf, gx0, gy0, gx1, gy1):
                    changed = True
                else:
                    kept_words.extend(words)
            if kept_words:
                new_lines.append(sorted(kept_words, key=lambda wd: extent(wd)[0]))
            elif lg:
                changed = True
        out.append(_with_lines(f, new_lines) if changed else f)
    return out


OFF_AXIS_CENTERED = 0.88   # centered subtitle zone threshold after removing static badges
OFF_AXIS_GAP = 3.0         # horizontal gap (in character heights) separating a stray box from the subtitle
OFF_AXIS_MIN_FRAMES = 250  # below this frame count the axis is unreliable (10 s at 25 fps)
OFF_AXIS_LOCAL_S = 30.0    # subtitles can shift mid-video: track local ±30 s axis


def _drop_off_axis(frames: list[PredictedFrames], fps: float) -> list[PredictedFrames]:
    """Strip stray off-axis text from a centered subtitle zone (e.g., song credits or scene labels).

    Wide zones can catch side credits or scene text beside a centered subtitle. This acts only when
    the zone is genuinely centered (>=88% of weighted reads cross the learned axis) and never
    drops text appearing inside neighboring (+/-1 s) subtitle reads or on the local (+/-30 s) axis.
    """
    from bisect import bisect_left, bisect_right
    from qiroocr.extraction.postprocess import fold

    extents: dict[int, tuple[float, float, float]] = {}     # se mira cada caja varias veces

    def extent(word):
        found = extents.get(id(word))
        if found is None:
            xs = [p[0] for p in word.bounding_box]
            ys = [p[1] for p in word.bounding_box]
            found = extents[id(word)] = (min(xs), max(xs), max(ys) - min(ys))
        return found

    def height(words):
        hs = sorted(extent(w)[2] for w in words)
        return max(1.0, hs[len(hs) // 2])

    def span(words):
        return min(extent(w)[0] for w in words), max(extent(w)[1] for w in words)

    weighted, rows = [], []     # rows: (frame, center, weight, text) in order, for local axis
    for frame in frames:
        weight = max(1, min(50, frame.end_index - frame.start_index + 1))
        for line in frame.lines:
            x0, x1 = span(line)
            weighted.append(((x0 + x1) / 2, x0, x1, height(line), weight))
            rows.append((frame.start_index, (x0 + x1) / 2, weight,
                         fold("".join(w.text for w in line).replace(" ", ""))))
    total = sum(w for *_, w in weighted)
    if total < OFF_AXIS_MIN_FRAMES:
        return frames
    weighted.sort()
    half, acc, axis = total / 2, 0, weighted[-1][0]
    for center, *_, w in weighted:
        acc += w
        if acc >= half:
            axis = center
            break
    crosses = lambda x0, x1, h: x0 <= axis + h and x1 >= axis - h
    if sum(w for _, x0, x1, h, w in weighted if crosses(x0, x1, h)) < OFF_AXIS_CENTERED * total:
        return frames

    def pieces(line):
        """Split a line wherever there is a wide gap between boxes."""
        h = height(line)
        ordered = sorted(line, key=lambda w: extent(w)[0])
        groups = [[ordered[0]]]
        for word in ordered[1:]:
            if extent(word)[0] - span(groups[-1])[1] > OFF_AXIS_GAP * h:
                groups.append([word])
            else:
                groups[-1].append(word)
        return [(g, crosses(*span(g), h)) for g in groups]

    # Subtitle text crossing the axis per frame, so partial readings are preserved.
    centred = sorted((f.start_index, fold("".join(w.text for line in f.lines for g, ok in pieces(line) if ok
                                                  for w in g).replace(" ", "")))
                     for f in frames if f.lines)
    starts = [s for s, _ in centred]
    near = round(fps)

    def inside_subtitle(text, index):
        lo, hi = bisect_left(starts, index - near), bisect_right(starts, index + near)
        return any(text and text in other for _, other in centred[lo:hi])

    row_starts = [r[0] for r in rows]
    window = round(OFF_AXIS_LOCAL_S * fps)

    def on_local_axis(group, h, text, index):
        """Return whether the group crosses the axis of nearby lines (excluding this same text)."""
        lo, hi = bisect_left(row_starts, index - window), bisect_right(row_starts, index + window)
        around = sorted((c, w) for _, c, w, t in rows[lo:hi] if text not in t)
        half, acc = sum(w for _, w in around) / 2, 0
        for center, w in around:
            acc += w
            if acc >= half:
                x0, x1 = span(group)
                return x0 <= center + h and x1 >= center - h
        return False

    def keep(group, h, index):
        text = fold("".join(w.text for w in group).replace(" ", ""))
        return inside_subtitle(text, index) or (bool(text) and on_local_axis(group, h, text, index))

    out: list[PredictedFrames] = []
    for frame in frames:
        lines, changed = [], False
        for line in frame.lines:
            parts = pieces(line)
            if all(ok for _, ok in parts):
                lines.append(line)
                continue
            h = height(line)
            kept = [w for group, ok in parts if ok or keep(group, h, frame.start_index) for w in group]
            changed |= len(kept) != len(line)
            if kept:
                lines.append(sorted(kept, key=lambda w: extent(w)[0]))
        out.append(_with_lines(frame, lines) if changed else frame)
    return out


def _group(frames: list[PredictedFrames], sim_threshold: int, fps: float) -> list[PredictedSubtitle]:
    """Port of ``Video._generate_subtitles`` / ``_append_sub`` (videocr/video.py:173-196)."""
    subs: list[PredictedSubtitle] = []
    max_frame_merge_diff = int(0.09 * fps)
    empty_run = 0

    for frame in frames:
        if not frame.lines or frame.confidence <= 0:
            empty_run += max(1, frame.end_index - frame.start_index + 1)
            continue
        sub = PredictedSubtitle([frame], sim_threshold)
        if len(sub.frames) == 0:
            empty_run += max(1, frame.end_index - frame.start_index + 1)
            continue
        merged_with_last = False
        if subs:
            last = subs[-1]
            last_dur = last.index_end - last.index_start + 1
            if (len(last.frames[0].lines) > 0
                    and sub.index_start - last.index_end <= max_frame_merge_diff
                    and not (empty_run >= 2 and last_dur >= 3)
                    and last.is_similar_to(sub)):
                del subs[-1]
                prev_gap = getattr(last, "gap_before_empty_frames", 0)
                sub = PredictedSubtitle(last.frames + sub.frames, sub.sim_threshold)
                if prev_gap > 0:
                    sub.gap_before_empty_frames = prev_gap
                merged_with_last = True
        if not merged_with_last and empty_run > 0:
            sub.gap_before_empty_frames = empty_run
        empty_run = 0
        subs.append(sub)

    out: list[PredictedSubtitle] = []
    for s in subs:
        if not s.frames or len(s.frames[0].lines) == 0:
            continue
        parts = _split_runs(s, fps)
        gap_before = getattr(s, "gap_before_empty_frames", 0)
        if gap_before > 0 and parts:
            parts[0].gap_before_empty_frames = gap_before
        out.extend(parts)
    return out


def _split_runs(sub: PredictedSubtitle, fps: float, similarity: float = 0.80) -> list[PredictedSubtitle]:
    """Split adjacent subtitles that ``partial_ratio`` merged because one contains the other.

    Only splits between stable runs (>=0.2 s, or >=0.4 s when one contains the other) of
    distinct texts; brief 1-2 frame fade flashes remain attached to their neighbor. Staged
    growth/shrinkage where both stages last >=0.4 s are also split cleanly so each stage keeps
    accurate timing, while continuous frame-by-frame fade-in remains a single line.
    """
    from difflib import SequenceMatcher
    from qiroocr.extraction.postprocess import (
        fold,
        is_layout_recentered_jump,
        is_stage_text as stage_change,
    )
    norm = lambda t: fold("".join(t.split()))      # script flicker must not break a run
    pf_boxes = lambda f: [w.bounding_box for line in getattr(f, "lines", ()) for w in line]

    runs: list[list[PredictedFrames]] = []
    for frame in sub.frames:
        if (
            runs
            and SequenceMatcher(None, norm(runs[-1][0].text), norm(frame.text)).ratio() >= similarity
            and not stage_change(runs[-1][0].text, frame.text)
            and not is_layout_recentered_jump(runs[-1][0].text, pf_boxes(runs[-1][0]), frame.text, pf_boxes(frame))
        ):
            runs[-1].append(frame)
        else:
            runs.append([frame])
    if len(runs) < 2:
        return [sub]
    span = lambda run: run[-1].end_index - run[0].start_index + 1
    stable_min, contained_min = max(3, round(0.2 * fps)), max(5, round(0.4 * fps))
    best_frame = lambda run: max(run, key=lambda f: f.confidence)
    best = lambda run: norm(best_frame(run).text)
    groups: list[list[PredictedFrames]] = []
    anchor, anchor_span, anchor_boxes = None, 0, None          # stable run defining the current group
    for run in runs:
        bf = best_frame(run)
        text, length, rboxes = norm(bf.text), span(run), pf_boxes(bf)
        stable = length >= stable_min
        if groups and stable and anchor is not None:
            contained = stage_change(anchor, text)
            both_long = min(length, anchor_span) >= contained_min
            recentered = min(length, anchor_span) >= 3 and is_layout_recentered_jump(anchor, anchor_boxes, text, rboxes)
            different = SequenceMatcher(None, anchor, text).ratio() < similarity
            if (different and (not contained or both_long)) or (contained and both_long) or recentered:
                groups.append(list(run))
                anchor, anchor_span, anchor_boxes = text, length, rboxes
                continue
        if groups:
            groups[-1].extend(run)
        else:
            groups.append(list(run))
        if stable and anchor is None:
            anchor, anchor_span, anchor_boxes = text, length, rboxes
    if len(groups) < 2:
        return [sub]
    return [PredictedSubtitle(g, sub.sim_threshold) for g in groups]


def _to_extracted(zone: Zone, sub: PredictedSubtitle) -> ExtractedSub:
    """Convert to ExtractedSub while preserving text provenance.

    ``PredictedSubtitle`` keeps the highest-confidence frame's reading; that frame is also what
    Google Lens re-reads, and its bounding boxes drive tight cropping. When multiple nearly
    identical readings differ by 1 character, weighted majority consensus wins if its confidence
    is within 0.03 of the max.
    """
    from difflib import SequenceMatcher
    win_text = sub.text
    best = max((f for f in sub.frames if f.text == win_text), key=lambda f: f.confidence, default=None) \
        or max(sub.frames, key=lambda f: f.confidence)
    if len(sub.frames) >= 3:
        counts: dict[str, int] = {}
        weights: dict[str, float] = {}
        max_c: dict[str, float] = {}
        for f in sub.frames:
            t = f.text
            counts[t] = counts.get(t, 0) + 1
            dur_w = float(max(1, min(12, f.end_index - f.start_index + 1)))
            weights[t] = weights.get(t, 0.0) + dur_w * float(f.confidence)
            if t not in max_c or float(f.confidence) > max_c[t]:
                max_c[t] = float(f.confidence)
        if len(counts) >= 2:
            top_t = max(counts, key=lambda t: (counts[t], weights[t], max_c[t]))
            if (
                top_t != win_text
                and counts[top_t] >= 2
                and counts[top_t] > counts.get(win_text, 0)
                and max_c[top_t] >= float(best.confidence) - 0.03
                and SequenceMatcher(None, top_t, win_text).ratio() >= 0.85
            ):
                win_text = top_t
                best = max((f for f in sub.frames if f.text == win_text), key=lambda f: f.confidence, default=best)
    boxes = [word.bounding_box for line in best.lines for word in line]
    alternatives={}
    for frame in sub.frames:
        if frame.text not in alternatives or frame.confidence>alternatives[frame.text].confidence:
            alternatives[frame.text]=frame
    changes=[]
    previous=None
    for frame in sorted(sub.frames,key=lambda f:f.start_index):
        if frame.text!=previous:
            changes.append({"text":frame.text,"frame":frame.start_index,"confidence":float(frame.confidence)})
            previous=frame.text
    val = {"changes": changes}
    gap_before = getattr(sub, "gap_before_empty_frames", 0)
    if gap_before > 0:
        val["gap_before_empty_frames"] = int(gap_before)
    return ExtractedSub(
        zone_id=zone.id,
        zone_name=zone.name,
        style_name=zone.style.ass_name(),
        frame_start=sub.index_start,
        frame_end=sub.index_end,
        text=win_text,
        confidence=float(best.confidence),
        best_frame=best.start_index,
        boxes=boxes,
        candidates=[{"text": f.text, "frame": f.start_index, "confidence": float(f.confidence)}
                    for f in sorted(alternatives.values(), key=lambda f: (f.text == win_text, f.confidence), reverse=True)],
        validation=val,
    )


def _eta(started: float, done: int, total: int) -> str:
    elapsed = time.time() - started
    if done <= 0 or elapsed <= 0:
        return ""
    remaining = (total - done) / (done / elapsed)
    return f"{_hms(elapsed)} / {_hms(remaining)}"


def _hms(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
