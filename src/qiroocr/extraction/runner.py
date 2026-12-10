"""Orchestrate a full extraction: OCR -> merge -> Lens -> output files.

Used by both the GUI (via ``workers.ExtractWorker``) and ``--cli``, so both paths
execute the exact same steps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from qiroocr.extraction.pipeline import ProgressCb, VideoInfo, extract  # noqa: F401
from qiroocr.extraction.postprocess import merge_similar, stage_frames_for
from qiroocr.extraction.writer import resolve_output_base, write_ass, write_srt
from qiroocr.models import ExtractedSub, Preset, ZoneReport
from qiroocr.session import (
    PHASE_CLEANUP,
    PHASE_GROUPED,
    PHASE_LENS,
    PHASE_MERGED,
    PHASE_TEMPORAL, PHASE_VALIDATING, PHASE_VALIDATED,
)


@dataclass
class ExtractionResult:
    info: VideoInfo
    by_zone: dict[str, list[ExtractedSub]] = field(default_factory=dict)
    reports: list[ZoneReport] = field(default_factory=list)
    elapsed: float = 0.0
    lens_calls: int = 0
    lens_note: str = ""     # Nonfatal warning (Lens unavailable, limit reached, etc.).
    gemini_calls: int = 0
    grouped: int = 0                    # Automatically merged bursts.
    suggestions: list = field(default_factory=list)   # Ambiguous bursts for the dialog.
    cleanup_report = None               # Language cleanup report.
    phase_times: dict = field(default_factory=dict)   # Seconds per phase, based on progress messages.

    @property
    def subs(self) -> list[ExtractedSub]:
        """All subtitles across all zones, sorted by time.

        Includes discarded lines so the table can show and restore them. File writers
        must filter them with ``writer.exportable``.
        """
        flat = [s for subs in self.by_zone.values() for s in subs]
        return sorted(flat, key=lambda s: (s.frame_start, s.frame_end))

    def total(self) -> int:
        """Lines to export, excluding discarded lines."""
        return sum(1 for subs in self.by_zone.values() for s in subs if not s.deleted)


def _release_fast_engine_cache() -> None:
    """Free the GPU sessions a previous Fast run keeps cached (several GB on CUDA).

    Without this, Complete started later in the same process has far less VRAM and
    runs about twice as slow. Fast runs back to back still reuse the cache.
    """
    import sys
    local_ocr = sys.modules.get("qiroocr_fast.local_ocr")
    if local_ocr is not None:
        local_ocr.release_engine_cache()


def run_extraction(
    video_path: str,
    preset: Preset,
    cfg,
    progress: ProgressCb | None = None,
    is_cancelled=None,
    saver=None,
) -> ExtractionResult:
    """Run OCR on active zones, merge duplicates, and optionally review with Lens.

    ``saver`` (a ``session.SessionSaver``) persists progress during OCR and at phase
    boundaries. An interrupted OCR session resumes at its saved frame instead of
    re-running the whole video. With ``None``, nothing is saved.
    """
    started = time.time()
    # Measure phase duration between phase changes in progress messages.
    phase_times: dict[str, float] = {}
    current = {"phase": None, "since": time.monotonic()}
    outer_progress = progress

    def _tick_phase(phase):
        now = time.monotonic()
        if current["phase"] is not None:
            phase_times[current["phase"]] = phase_times.get(current["phase"], 0.0) + now - current["since"]
        current["phase"], current["since"] = phase, now

    def progress(phase, done, total, msg=""):
        if phase != current["phase"]:
            _tick_phase(phase)
        if outer_progress is not None:
            outer_progress(phase, done, total, msg)
    from qiroocr.validation.runner import _cancel
    _cancel(is_cancelled)
    from qiroocr.extraction.pipeline import probe
    from qiroocr.extraction.signs import sign_zone, SIGN_ZONE
    from qiroocr.validation.runner import refine_boundaries, validate_all
    from qiroocr.session import PHASE_OCR
    zones = preset.enabled_zones()
    if not zones and not cfg.signs.get("enabled"):
        raise ValueError("The preset has no active zones.")
    if str(cfg.globals.get("engine", "paddle")) == "fast" and zones:
        return _run_fast(video_path, preset, cfg, zones, progress, is_cancelled, saver, started,
                         _start_gemini_video(video_path, zones, cfg, is_cancelled))
    _release_fast_engine_cache()
    session = getattr(saver, "session", None)
    ocr_reuse_cache = {} if cfg.globals.get("speed_reuse_ocr",False) else None
    phases = [PHASE_MERGED, PHASE_TEMPORAL, PHASE_VALIDATING, PHASE_VALIDATED,
              PHASE_LENS, PHASE_CLEANUP, PHASE_GROUPED]
    resumed = bool(session and session.phase in phases and session.by_zone)
    resume_phase = session.phase if resumed else PHASE_OCR
    def reached(phase):
        return resumed and phase in session.completed_phases
    # In Gemini video mode, upload starts now and runs concurrently with OCR.
    video_job = None if reached(PHASE_GROUPED) else _start_gemini_video(video_path, zones, cfg, is_cancelled)
    shared_pool = None
    roi_cache = None
    ocr_frame_cache = None
    if resumed:
        info = probe(video_path, is_cancelled=is_cancelled) if is_cancelled else probe(video_path)
        by_zone = session.by_zone
    else:
        from qiroocr.extraction.timeline import RoiCache
        roi_cache = RoiCache()
        ocr_frame_cache = {}
        settings = dict(cfg.globals, signs=dict(cfg.signs))
        fast_signs = bool(cfg.signs.get("enabled")) and bool(cfg.signs.get("fast_scan", True))
        preliminary = None
        if not zones:
            preliminary = probe(video_path, is_cancelled=is_cancelled) if is_cancelled else probe(video_path)
            full = sign_zone(preliminary.width, preliminary.height)
            # A full-frame scan with no dialogue zones is handled by the sign tracker.
            settings["signs"] = dict(cfg.signs, enabled=True)
            settings["scan_only"] = True
            zones = [full]
        from qiroocr.extraction import pipeline as _pipe
        if (
            (cfg.validation.get("enabled", True) or fast_signs)
            and _pipe.OcrPool is _pipe._DEFAULT_OCR_POOL
            and not _pipe._on_cpu_hint(settings)
            and _pipe._can_share_gpu_pool(settings, False)
        ):
            shared_pool = _pipe.create_ocr_pool(settings, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache)
            try:
                for lang in sorted({(z.effective("lang", settings) or "ch") for z in zones}):
                    _cancel(is_cancelled)
                    shared_pool.get(lang)
            except BaseException:
                shared_pool.close()
                raise
        try:
            resume_from, resume_subs = saver.resume_point() if saver is not None else (-1, None)
            reuse_arg = {"ocr_reuse_cache": ocr_reuse_cache} if ocr_reuse_cache is not None else {}
            pool_arg = {"shared_pool": shared_pool, "keep_pool_open": True} if shared_pool is not None else {}
            if settings.get("scan_only") and fast_signs:
                from qiroocr.extraction.sign_scanner import scan_signs_fast
                info = preliminary
                sign_pool = shared_pool if shared_pool is not None else _pipe.create_ocr_pool(settings, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache)
                try:
                    by_zone = {SIGN_ZONE: scan_signs_fast(video_path, info, [], settings, sign_pool, progress, is_cancelled)}
                finally:
                    if shared_pool is None and hasattr(sign_pool, "close"):
                        sign_pool.close()
            else:
                if fast_signs:
                    settings["signs"] = dict(settings["signs"], _runner_fast_signs=True)
                cache_arg = {"roi_cache": roi_cache, "ocr_frame_cache": ocr_frame_cache}
                info_arg = {"info": preliminary} if preliminary is not None else {}
                info, by_zone = extract(video_path, zones, settings, progress, is_cancelled,
                    on_checkpoint=(saver.on_ocr if saver is not None else None),
                    checkpoint_every_s=(saver.interval if saver is not None else 20.0),
                    resume_from=resume_from, resume_subs=resume_subs, **reuse_arg, **pool_arg, **cache_arg, **info_arg)
                if fast_signs and not (resume_subs and SIGN_ZONE in resume_subs):
                    from qiroocr.extraction.sign_scanner import scan_signs_fast
                    sign_pool = shared_pool if shared_pool is not None else _pipe.create_ocr_pool(settings, is_cancelled=is_cancelled, ocr_reuse_cache=ocr_reuse_cache)
                    try:
                        by_zone[SIGN_ZONE] = scan_signs_fast(video_path, info, zones, settings, sign_pool, progress, is_cancelled)
                    finally:
                        if shared_pool is None and hasattr(sign_pool, "close"):
                            sign_pool.close()
            threshold = float(cfg.globals.get("merge_similarity", 0.80))
            for zone_id, subs in by_zone.items():
                by_zone[zone_id] = merge_similar(subs, threshold, max_gap_frames=max(1, round(info.fps * .09)),
                                                 stage_frames=stage_frames_for(info.fps))
            _checkpoint(saver, PHASE_MERGED, info, by_zone)
        except BaseException:
            if shared_pool is not None:
                shared_pool.close()
            raise
    if SIGN_ZONE in by_zone and not any(z.id == SIGN_ZONE for z in zones):
        zones = [*zones, sign_zone(info.width,info.height)]
    if info.timeline:
        for subs in by_zone.values():
            for sub in subs: info.timeline.apply(sub)
    result = ExtractionResult(info=info, by_zone=by_zone)
    last_checkpoint = [0.0]
    def partial(phase):
        if time.monotonic()-last_checkpoint[0] >= 2:
            last_checkpoint[0]=time.monotonic()
            _checkpoint(saver,phase,info,by_zone)
    try:
        if not reached(PHASE_LENS):
            # Before validation: end credits should not spend decider or Lens calls.
            _clean_ending(by_zone, info.fps, cfg, result)
        if not reached(PHASE_TEMPORAL) and not reached(PHASE_LENS):
            from qiroocr.extraction.stable_dialogues import verify_adjacent_similar_dialogues
            joined = verify_adjacent_similar_dialogues(
                video_path, zones, by_zone, cfg, pool=shared_pool, fps=info.fps, is_cancelled=is_cancelled,
            )
            if joined and info.timeline:
                for subs in by_zone.values():
                    for sub in subs:
                        info.timeline.apply(sub)
        from qiroocr.validation.runner import fingerprint, validation_targets
        pending_validation=any(s.validation_status in ("pending","failed") or s.validation.get("fingerprint")!=fingerprint(s,cfg.validation) for s in validation_targets(by_zone,cfg.validation))
        _cancel(is_cancelled)
        if cfg.validation.get("enabled",True) and (not reached(PHASE_VALIDATED) or pending_validation):
            _checkpoint(saver,PHASE_TEMPORAL,info,by_zone)
            try:
                reuse_arg = {"ocr_reuse_cache":ocr_reuse_cache} if ocr_reuse_cache is not None else {}
                pool_arg = {"shared_pool": shared_pool} if shared_pool is not None else {}
                rc_arg = {"roi_cache": roi_cache} if roi_cache is not None else {}
                oc_arg = {"ocr_frame_cache": ocr_frame_cache} if ocr_frame_cache is not None else {}
                refine_boundaries(video_path,zones,by_zone,cfg,progress,is_cancelled,
                                  checkpoint=lambda:partial(PHASE_TEMPORAL), **reuse_arg, **pool_arg, **rc_arg, **oc_arg)
            except BaseException:
                _checkpoint(saver,PHASE_TEMPORAL,info,by_zone)
                raise
            finally:
                if shared_pool is not None:
                    shared_pool.close()
                    shared_pool = None
            _checkpoint(saver,PHASE_VALIDATING,info,by_zone)
            try:
                val_rc = {"roi_cache": roi_cache, "info": info} if roi_cache is not None else {"info": info}
                validate_all(video_path,zones,by_zone,cfg,progress,is_cancelled,
                             checkpoint=lambda:partial(PHASE_VALIDATING), **val_rc)
            except BaseException:
                _checkpoint(saver,PHASE_VALIDATING,info,by_zone)
                raise
            from qiroocr.validation.duplicates import remove_duplicates
            remove_duplicates(result.subs,zones,auto=cfg.validation.get("auto_correct",True))
            for sub in result.subs:
                if sub.event_kind == "sign" and not sub.position and sub.boxes:
                    from qiroocr.extraction.signs import rect
                    zone = next((z for z in zones if z.id == sub.zone_id), None)
                    bounds = rect([p for box in sub.boxes for p in box])
                    sub.position = [bounds[0]+(zone.x if zone else 0), bounds[1]+(zone.y if zone else 0)]
            _checkpoint(saver,PHASE_VALIDATED,info,by_zone)
    finally:
        if roi_cache is not None:
            roi_cache.clear()
        if shared_pool is not None:
            shared_pool.close()
            shared_pool = None
    _cancel(is_cancelled)
    if cfg.lens.get("enabled") and not reached(PHASE_LENS):
        try:
            from qiroocr.lens.refine import refine_low_confidence
            result.lens_calls,result.lens_note = refine_low_confidence(
                video_path,zones,by_zone,cfg,progress,is_cancelled)
        except ImportError as exc:
            result.lens_note=f"Google Lens unavailable: {exc}"
        except BaseException:
            # Keep staged Lens proposals if post-Lens visual validation fails.
            # Lens is still incomplete, so resuming must revisit this stage.
            _checkpoint(saver,PHASE_VALIDATED,info,by_zone,result.lens_note)
            raise
        _checkpoint(saver,PHASE_LENS,info,by_zone,result.lens_note)
    _cancel(is_cancelled)
    if cfg.cleanup.get("enabled") and not reached(PHASE_CLEANUP):
        from qiroocr.cleanup.runner import clean_by_language
        try:
            result.cleanup_report=clean_by_language(video_path,zones,by_zone,cfg,progress,is_cancelled)
        except BaseException:
            _checkpoint(saver,PHASE_LENS if reached(PHASE_LENS) or cfg.lens.get("enabled") else PHASE_VALIDATED,info,by_zone)
            raise
        _checkpoint(saver,PHASE_CLEANUP,info,by_zone)
    _cancel(is_cancelled)
    if not reached(PHASE_GROUPED):
        _run_gemini(video_path, zones, by_zone, cfg, progress, is_cancelled, result, video_job)
    _tick_phase("grouping")
    if cfg.grouping.get("enabled",True) and not reached(PHASE_GROUPED):
        from qiroocr.extraction.stable_dialogues import verify_adjacent_similar_dialogues
        verify_adjacent_similar_dialogues(
            video_path, zones, by_zone, cfg, pool=None, fps=info.fps, is_cancelled=is_cancelled, skip_checked=True,
        )
        from qiroocr.extraction.grouping import group_all
        result.grouped,result.suggestions=group_all([s for s in result.subs if s.event_kind!="sign"],info.fps,cfg)
        if str(cfg.globals.get("normalize_script", "none")) == "simplified":
            from qiroocr.extraction.postprocess import normalize_script
            for sub in result.subs:
                if not sub.deleted and not sub.edited and sub.event_kind == "dialogue":
                    normed = normalize_script(sub.text, "simplified")
                    if normed != sub.text:
                        if not sub.original:
                            sub.original = sub.snapshot()
                        sub.text = normed
        _checkpoint(saver,PHASE_GROUPED,info,by_zone)
    if info.timeline:
        for sub in result.subs: info.timeline.apply(sub)
    result.reports=_build_reports(zones,by_zone,cfg)
    _tick_phase(None)
    result.phase_times=phase_times
    result.elapsed=time.time()-started
    if saver is not None: saver.finish(result)
    return result


def _run_fast(video_path, preset, cfg, zones, progress, is_cancelled, saver, started, video_job=None) -> ExtractionResult:
    """Run the fast engine (QiroJudge/OneJev + Lens): same zones, table, session, and export
    as classic mode, without PaddleOCR, validation, or post-review."""
    from qiroocr.extraction.fast_engine import extract_fast
    from qiroocr.extraction.pipeline import probe
    info = probe(video_path, is_cancelled=is_cancelled) if is_cancelled else probe(video_path)
    t0 = time.monotonic()
    if progress is not None:
        progress("prep", 0, 0, "Fast engine: preparing…")
    by_zone = extract_fast(video_path, info, zones, cfg, progress, is_cancelled)
    result = ExtractionResult(info=info, by_zone=by_zone)
    _clean_ending(by_zone, info.fps, cfg, result)
    from qiroocr.extraction.stable_dialogues import verify_adjacent_similar_dialogues
    verify_adjacent_similar_dialogues(video_path, zones, by_zone, cfg, pool=None, fps=info.fps, is_cancelled=is_cancelled)
    _run_gemini(video_path, zones, by_zone, cfg, progress, is_cancelled, result, video_job)
    if info.timeline:
        for sub in result.subs:
            info.timeline.apply(sub)
    _checkpoint(saver, PHASE_GROUPED, info, by_zone)
    result.reports = _build_reports(zones, by_zone, cfg)
    result.phase_times = {"fast": time.monotonic() - t0}
    result.elapsed = time.time() - started
    if saver is not None:
        saver.finish(result)
    return result


def _clean_ending(by_zone, fps, cfg, result) -> None:
    """Mark end credits and fading-line residue without deleting them."""
    from qiroocr.extraction.credits import clean_ending
    try:
        note = clean_ending(by_zone, fps, cfg.grouping)
    except Exception as exc:  # noqa: BLE001 - optional cleanup must not abort extraction
        note = f"Could not clean the credits: {exc}"
    result.lens_note = " ".join(n for n in (result.lens_note, note) if n)


def _gemini_ready(cfg) -> bool:
    g = cfg.data.get("gemini") or {}
    if not g.get("enabled"):
        return False
    from qiroocr.gemini.client import resolve_key
    return bool(resolve_key(g))


def _start_gemini_video(video_path, zones, cfg, is_cancelled):
    """Start preparing and uploading the video for Gemini video mode, or return None."""
    g = cfg.data.get("gemini") or {}
    if not _gemini_ready(cfg) or g.get("source", "video") != "video" or \
            not (g.get("add_signs", True) or g.get("video_save_ass")):
        return None
    from qiroocr.gemini.video import VideoJob
    return VideoJob(video_path, zones, cfg, is_cancelled)


def _run_gemini(video_path, zones, by_zone, cfg, progress, is_cancelled, result, video_job=None) -> None:
    """Optionally review text and signs with Gemini; failure does not abort extraction."""
    if not _gemini_ready(cfg):
        return
    from qiroocr.extraction.pipeline import ExtractionCancelled
    from qiroocr.extraction.signs import SIGN_ZONE, sign_zone
    from qiroocr.gemini.refine import run_gemini
    g = cfg.data.get("gemini") or {}
    if g.get("add_signs", True) and not any(z.id == SIGN_ZONE for z in zones):
        zones = [*zones, sign_zone(result.info.width, result.info.height)]
    if progress is not None:
        progress("gemini", 0, 0, "Gemini: preparing…")
    try:
        result.gemini_calls, note = run_gemini(video_path, zones, by_zone, cfg, progress, is_cancelled, video_job)
    except ExtractionCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - review is optional
        note = f"Gemini is unavailable: {exc}"
    result.lens_note = " ".join(n for n in (result.lens_note, note) if n)


PHASE_LABELS = {
    "gemini": "Gemini (text and signs)",
    "fast": "Fast engine (OneJev + Lens)",
    "prep": "Loading PaddleOCR",
    "device": "GPU check",
    "ocr": "OCR (PaddleOCR)",
    "temporal": "Boundary review (PaddleOCR)",
    "validate": "Validation (OneJev)",
    "lens": "Google Lens",
    "cleanup": "Language cleanup",
    "grouping": "Final grouping",
}


def phase_summary(phase_times: dict, total: float) -> list[str]:
    """Format phase durations for display."""
    rows = []
    for key, secs in phase_times.items():
        if secs < 0.05:
            continue
        label = PHASE_LABELS.get(key, key)
        rows.append(f"  {label:<34} {secs/60:5.1f} min  ({secs:6.1f} s, {secs/max(total,1e-9)*100:4.1f} %)")
    rows.append(f"  {'Total':<34} {total/60:5.1f} min  ({total:6.1f} s)")
    return rows


def result_from_session(session, cfg) -> ExtractionResult:
    """Reconstruct an ``ExtractionResult`` from a saved session.

    Lives here rather than ``session.py`` to avoid a circular import: the runner
    already knows the session, not vice versa.
    """
    info = VideoInfo(
        path=session.video_path, fps=session.fps or 25.0,
        width=session.width, height=session.height, num_frames=session.num_frames,
    )
    if Path(session.video_path).is_file():
        from qiroocr.extraction.timeline import load_timeline
        info.timeline=load_timeline(session.video_path)
        for rows in session.by_zone.values():
            for sub in rows: info.timeline.apply(sub)
    result = ExtractionResult(
        info=info,
        by_zone={zid: list(subs) for zid, subs in session.by_zone.items()},
        reports=list(session.reports),
        elapsed=session.elapsed,
        lens_note=session.lens_note,
    )
    # Recompute grouping suggestions on recovery: they are not persisted, are instant to
    # recompute, and keep the Suggestions button working after recovery.
    if cfg.grouping.get("enabled", True):
        try:
            from qiroocr.extraction.grouping import find_suggestions

            result.suggestions = find_suggestions(result.subs, info.fps, cfg)
        except Exception:           # noqa: BLE001 - suggestions must not prevent recovery
            result.suggestions = []
    return result


def _checkpoint(saver, phase: str, info, by_zone: dict, note: str = "") -> None:
    """Save phase completion without letting a disk error abort extraction."""
    if saver is None:
        return
    try:
        saver.on_phase(phase, info, by_zone, note)
    except Exception as exc:            # noqa: BLE001 - saving must not be fatal
        print(f"Could not save the checkpoint ({phase}): {exc}")


def write_outputs(result: ExtractionResult, preset: Preset, cfg, video_path: str) -> list[Path]:
    """Write ASS and/or SRT files according to settings and return generated paths."""
    base = resolve_output_base(video_path, cfg.output)
    base.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    subs = result.subs
    if result.info.timeline:
        for sub in subs: result.info.timeline.apply(sub)

    if cfg.output.get("write_ass", True):
        ass_path = base.with_suffix(".ass")
        write_ass(
            ass_path, subs, preset.enabled_zones(), result.info.fps,
            result.info.width, result.info.height, video_path=video_path,
            sign_style=getattr(preset, "sign_style", None),
            sign_format=cfg.output.get("sign_format", "simple"),
            desc_fs=int(cfg.output.get("sign_desc_fs", 40) or 40),
            times=result.info.timeline.times if result.info.timeline else None,
        )
        written.append(ass_path)

    if cfg.output.get("write_srt", True):
        srt_path = base.with_suffix(".srt")
        write_srt(srt_path, subs, result.info.fps)
        written.append(srt_path)

    return written


def _build_reports(zones, by_zone, cfg) -> list[ZoneReport]:
    limit = float(cfg.lens.get("trigger_below_conf", 85))
    reports: list[ZoneReport] = []
    for zone in zones:
        subs = [s for s in by_zone.get(zone.id, []) if not s.deleted]
        reports.append(ZoneReport(
            zone_id=zone.id,
            zone_name=zone.name,
            subs=len(subs),
            low_conf=sum(1 for s in subs if s.confidence * 100 < limit),
            lens_fixed=sum(1 for s in subs if s.source == "lens"),
        ))
    return reports
