"""Second-pass Google Lens review for low-confidence PaddleOCR lines.

Lines below the configured confidence threshold are reread by sending Google Lens a
tightened, enlarged crop from the frame where the text originated. If Lens is unavailable,
extraction continues with PaddleOCR readings and never aborts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import queue
import tempfile
import threading
import time
from pathlib import Path

import cv2

from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.i18n import tr, trf
from qiroocr.lens.client import LensClient, LensUnavailable
from qiroocr.lens.crops import cleanup_dir, crop_for
from qiroocr.models import ExtractedSub, Zone


def pending_retries(by_zone: dict[str, list[ExtractedSub]]) -> list[ExtractedSub]:
    """Lines without a Lens response that can be retried."""
    return [sub for subs in by_zone.values() for sub in subs if sub.needs_lens_retry()]


def refine_low_confidence(
    video_path: str,
    zones: list[Zone],
    by_zone: dict[str, list[ExtractedSub]],
    cfg,
    progress=None,
    is_cancelled=None,
    only: list[ExtractedSub] | None = None,
) -> tuple[int, str]:
    """Reread uncertain lines and return (calls_made, ui_note).

    When ``only`` is provided, confidence filtering is bypassed to retry only those
    specific lines (used by the "Retry Lens" button).
    """
    from qiroocr.validation.runner import validate_all, refine_boundaries, with_sign_zone, selective_ids
    zones = with_sign_zone(video_path,zones,by_zone)
    selected = None
    if cfg.validation.get("enabled", True):
        selected = selective_ids(by_zone, cfg.validation) if cfg.validation.get("selective", False) else None
        target_rows = {
            key: [
                s for s in rows
                if (only is None or s in only)
                and s.validation_status in ("pending", "failed")
                and (selected is None or only is not None or id(s) in selected or not s.validation.get("temporal_complete"))
            ]
            for key, rows in by_zone.items()
        }
        if any(target_rows.values()):
            refine_boundaries(video_path, zones, target_rows, cfg, progress, is_cancelled)
            validate_all(video_path, zones, by_zone if selected is not None and only is None else target_rows, cfg, progress, is_cancelled)
    lens_cfg = cfg.lens
    limit = float(lens_cfg.get("trigger_below_conf", 85))
    max_calls = int(lens_cfg.get("max_calls", 200))
    delay = max(0, int(lens_cfg.get("delay_ms", 300))) / 1000.0
    abort_after = max(1, int(lens_cfg.get("abort_after_failures", 3)))
    lang = lens_cfg.get("ocr_language") or None
    zone_by_id = {z.id: z for z in zones}

    if only is not None:
        candidates = [s for s in only if s.zone_id in zone_by_id and not s.deleted and not s.edited]
    else:
        candidates = [
            sub
            for subs in by_zone.values()
            for sub in subs
            if not sub.deleted and not sub.edited and sub.zone_id in zone_by_id
            and not (sub.validation.get("local_fast_sign") and float(sub.confidence or 0.0) * 100 >= min(limit, 82.0))
            and ((cfg.validation.get("enabled") and (selected is None or id(sub) in selected) and sub.validation_status != "confirmed")
                 or (cfg.validation.get("enabled") and selected is not None and id(sub) not in selected and sub.confidence * 100 < limit)
                 or (not cfg.validation.get("enabled") and sub.confidence * 100 < limit))
        ]
    if not candidates:
        return 0, ""

    # Sort by frame to seek forward sequentially with short jumps.
    candidates.sort(key=lambda s: s.best_frame)
    note = ""
    if len(candidates) > max_calls:
        note = trf(
            "{} lines below the threshold, but the call limit is {}: the {} worst were reread.",
            len(candidates),
            max_calls,
            max_calls,
        )
        candidates.sort(key=lambda s: s.confidence)
        skipped = candidates[max_calls:]
        candidates = candidates[:max_calls]
        # Lines beyond the limit remain pending so the retry button can pick them up.
        for sub in skipped:
            sub.mark_lens_failed(tr("Call skipped: maximum number of calls reached."),
                                 pending=True)
        candidates.sort(key=lambda s: s.best_frame)

    def tick(done: int, total: int, msg: str = "") -> None:
        if progress is not None:
            progress("lens", done, total, msg)

    def check_cancel() -> None:
        if is_cancelled is not None and is_cancelled():
            raise ExtractionCancelled()

    total = len(candidates)
    tick(0, total, tr("Connecting to Google Lens…"))

    from qiroocr.extraction.timeline import AvCapture
    cap = AvCapture(video_path)
    if not cap.isOpened():
        return 0, tr("Could not reopen the video for Lens review.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="vse_lens_"))
    client = LensClient(cfg)
    calls = 0
    replaced = 0
    proposals=[]
    failures = 0
    last_error = ""
    workers = max(1, int(lens_cfg.get("workers", 4) or 1))

    done_upto = 0
    try:
        try:
            client.ping()
        except LensUnavailable as exc:
            for sub in candidates:
                sub.mark_lens_failed(str(exc), pending=True)
            return 0, trf("Google Lens unavailable: {}", exc)

        def _apply_lens_text(sub: ExtractedSub, text: str) -> None:
            nonlocal replaced
            sub.mark_lens_ok()
            text = (text or "").strip()
            if text:
                # Always keep the Lens reading so the results table can switch back and
                # forth with PaddleOCR without rerunning extraction.
                sub.lens_text = text
                if cfg.validation.get('enabled',True):
                    from qiroocr.validation.noise import stage_lens_candidate
                    if stage_lens_candidate(sub,text):proposals.append(sub)
                elif text != sub.paddle_text:
                    sub.use_source("lens")
                    replaced += 1
                else:
                    sub.source = "lens"   # Lens confirmed the PaddleOCR reading.

        if workers > 1 and len(candidates) >= 3 and delay < 1.0:
            prepared: list[tuple[int, ExtractedSub, Path | None]] = []
            for idx, sub in enumerate(candidates):
                check_cancel()
                crop = crop_for(cap, sub, zone_by_id[sub.zone_id], lens_cfg)
                if crop is None:
                    sub.mark_lens_failed(tr("Could not read that video frame."))
                    prepared.append((idx, sub, None))
                    continue
                png = tmp_dir / f"{idx}_{sub.zone_id}_{sub.best_frame}.png"
                if not cv2.imwrite(str(png), crop):
                    sub.mark_lens_failed(tr("Could not write the temporary crop."))
                    prepared.append((idx, sub, None))
                    continue
                prepared.append((idx, sub, png))

            n_workers = min(workers, len(candidates))
            client_pool: queue.Queue[LensClient] = queue.Queue()
            extra_clients: list[LensClient] = [client]
            client_pool.put(client)
            for _ in range(n_workers - 1):
                c_extra = LensClient(cfg)
                extra_clients.append(c_extra)
                client_pool.put(c_extra)

            abort_event = threading.Event()
            state_lock = threading.Lock()
            completed = 0

            def _do_one(item: tuple[int, ExtractedSub, Path | None]):
                nonlocal calls, failures, last_error, completed, done_upto
                idx, sub, png = item
                if png is None:
                    return
                if abort_event.is_set() or (is_cancelled is not None and is_cancelled()):
                    sub.mark_lens_failed(last_error or tr("Canceled before reaching this line."), pending=True)
                    return
                cli = client_pool.get()
                try:
                    prev_hits = getattr(cli, "cache_hits", 0)
                    text = cli.ocr(png, lang)
                    is_cache_hit = getattr(cli, "cache_hits", 0) > prev_hits
                    with state_lock:
                        calls += 1
                        failures = 0
                        completed += 1
                        done_upto = max(done_upto, completed)
                        _apply_lens_text(sub, text)
                        tick(completed, total, trf("{} corrected", replaced))
                    if delay and not is_cache_hit and not abort_event.is_set():
                        time.sleep(delay / n_workers)
                except LensUnavailable as exc:
                    with state_lock:
                        failures += 1
                        last_error = str(exc)
                        sub.mark_lens_failed(last_error)
                        completed += 1
                        done_upto = max(done_upto, completed)
                        if failures >= abort_after and not abort_event.is_set():
                            abort_event.set()
                            note_msg = trf(
                                "Review stopped after {} consecutive Lens errors: {} — {} lines were not reread; you can retry them from the table.",
                                failures,
                                last_error,
                                max(0, len(candidates) - completed),
                            )
                            nonlocal note
                            note = (note + " " if note else "") + note_msg
                finally:
                    png.unlink(missing_ok=True)
                    client_pool.put(cli)

            try:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = [pool.submit(_do_one, it) for it in prepared]
                    for fut in futs:
                        check_cancel()
                        fut.result()
            finally:
                for c_extra in extra_clients[1:]:
                    c_extra.close()
                client.retries_used += sum(c.retries_used for c in extra_clients[1:])
                client.restarts += sum(c.restarts for c in extra_clients[1:])
        else:
            for i, sub in enumerate(candidates, start=1):
                check_cancel()
                done_upto = i
                zone = zone_by_id[sub.zone_id]

                crop = crop_for(cap, sub, zone, lens_cfg)
                if crop is None:
                    sub.mark_lens_failed(tr("Could not read that video frame."))
                    continue

                png = tmp_dir / f"{sub.zone_id}_{sub.best_frame}.png"
                if not cv2.imwrite(str(png), crop):
                    sub.mark_lens_failed(tr("Could not write the temporary crop."))
                    continue

                prev_hits = getattr(client, "cache_hits", 0)
                try:
                    text = client.ocr(png, lang)
                    calls += 1
                    failures = 0          # Success resets the failure streak.
                except LensUnavailable as exc:
                    failures += 1
                    last_error = str(exc)
                    sub.mark_lens_failed(last_error)
                    # Multiple consecutive failures after retries indicate an outage;
                    # abort this pass and leave remaining lines pending for later retry.
                    if failures >= abort_after:
                        for rest in candidates[i:]:
                            rest.mark_lens_failed(last_error, pending=True)
                        note = (note + " " if note else "") + trf(
                            "Review stopped after {} consecutive Lens errors: {} — {} lines were not reread; you can retry them from the table.",
                            failures,
                            last_error,
                            len(candidates) - i,
                        )
                        done_upto = len(candidates)
                        break
                    continue
                finally:
                    png.unlink(missing_ok=True)

                is_cache_hit = getattr(client, "cache_hits", 0) > prev_hits
                _apply_lens_text(sub, text)
                tick(i, total, trf("{} corrected", replaced))
                if delay and not is_cache_hit:
                    time.sleep(delay)
    except ExtractionCancelled:
        # On cancellation, remaining unprocessed lines stay pending and retryable.
        for rest in candidates[done_upto:]:
            rest.mark_lens_failed(tr("Canceled before reaching this line."), pending=True)
        raise
    finally:
        cap.release()
        client.close()
        cleanup_dir(tmp_dir)

    tick(total, total, "")
    if proposals:
        targets={key:[s for s in rows if any(s is p for p in proposals)] for key,rows in by_zone.items()}
        validate_all(video_path,zones,targets,cfg,progress,is_cancelled)
        replaced=sum(not s.deleted and s.source=='lens' for s in proposals)
        note=(note+' ' if note else '')+trf('{} Lens suggestions verified locally.', len(proposals))
    if replaced:
        note = (note + " " if note else "") + trf("Lens corrected {} of {} lines.", replaced, calls)
    elif proposals:
        note = (note + " " if note else "") + tr("Unconfirmed proposals retain the previous reading.")
    elif calls:
        note = (note + " " if note else "") + trf(
            "Lens reviewed {} lines and confirmed the PaddleOCR text.",
            calls,
        )
    if client.retries_used:
        restarts = trf(" and {} worker restart(s)", client.restarts) if client.restarts else ""
        note += trf(
            " There were {} retry attempt(s) due to temporary errors{}.",
            client.retries_used,
            restarts,
        )
    return calls, note.strip()


