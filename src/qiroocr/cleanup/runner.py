"""Language cleanup: detect script mismatches and verify them with Google Lens.

Suspect lines are flagged based on expected writing system (see ``language.py``),
then reread with Lens using the same tightened crop as confidence review:

* **expected-language text** -> replaced and marked corrected;
* **nothing** -> discarded reversibly (remains visible and restorable in the table);
* **other-script text** -> kept and flagged for review (both engines see real text).

Without Lens available, nothing is deleted: suspects are only flagged and reported.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from qiroocr.cleanup import language
from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.i18n import tr, trf
from qiroocr.lens.client import LensClient, LensUnavailable
from qiroocr.lens.crops import cleanup_dir, crop_for
from qiroocr.models import ExtractedSub, Zone


@dataclass
class CleanupReport:
    """Cleanup results for the summary and table."""

    suspicious: int = 0
    changed: list[ExtractedSub] = field(default_factory=list)
    deleted: list[ExtractedSub] = field(default_factory=list)
    flagged: list[ExtractedSub] = field(default_factory=list)
    calls: int = 0
    note: str = ""

    def summary(self) -> str:
        if not self.suspicious:
            return tr("Language cleanup: nothing suspicious.")
        parts = [trf("{} suspicious", self.suspicious)]
        if self.changed:
            parts.append(trf("{} corrected", len(self.changed)))
        if self.deleted:
            parts.append(trf("{} removed", len(self.deleted)))
        if self.flagged:
            parts.append(trf("{} to review", len(self.flagged)))
        return tr("Language cleanup: ") + ", ".join(parts) + "."


def find_suspicious(by_zone: dict[str, list[ExtractedSub]], cfg) -> list[ExtractedSub]:
    """Find lines whose text does not match the expected language without modifying them."""
    profile = language.profile_of(cfg)
    threshold = language.threshold_of(cfg)
    found: list[ExtractedSub] = []
    for subs in by_zone.values():
        for sub in subs:
            if sub.deleted or sub.edited or sub.event_kind == "sign" or sub.validation_status == "confirmed":
                continue
            if language.is_suspicious(sub.text, profile, threshold):
                found.append(sub)
    return found


def clean_by_language(
    video_path: str,
    zones: list[Zone],
    by_zone: dict[str, list[ExtractedSub]],
    cfg,
    progress=None,
    is_cancelled=None,
) -> CleanupReport:
    """Run full language cleanup. Never raises on Lens unavailability or transient errors."""
    from qiroocr.validation.runner import validate_all, refine_boundaries, with_sign_zone, selective_ids
    zones = with_sign_zone(video_path,zones,by_zone)
    if cfg.validation.get("enabled", True):
        selected = selective_ids(by_zone, cfg.validation) if cfg.validation.get("selective", False) else None
        pending = {
            key: [
                s for s in rows
                if not s.deleted
                and s.validation_status in ("pending", "failed")
                and (selected is None or id(s) in selected or not s.validation.get("temporal_complete"))
            ]
            for key, rows in by_zone.items()
        }
        if any(pending.values()):
            refine_boundaries(video_path, zones, pending, cfg, progress, is_cancelled)
            validate_all(video_path, zones, by_zone if selected is not None else pending, cfg, progress, is_cancelled)
    lang = language.expected_language(cfg)
    profile = language.profile_of(cfg)
    threshold = language.threshold_of(cfg)
    report = CleanupReport()

    candidates = find_suspicious(by_zone, cfg)
    report.suspicious = len(candidates)
    if not candidates:
        return report

    if not cfg.cleanup.get("verify_with_lens", True):
        for sub in candidates:
            sub.flagged = "Language mismatch"
        report.flagged = list(candidates)
        report.note = trf(
            "{} lines appear not to be in {}; flagged for review (Lens verification is disabled).",
            len(candidates),
            language.profile_label(lang),
        )
        return report

    max_calls = int(cfg.cleanup.get("max_calls", 200))
    if len(candidates) > max_calls:
        report.note = trf(
            "{} suspicious lines, but the call limit is {}: the first {} were reviewed.",
            len(candidates),
            max_calls,
            max_calls,
        )
        candidates = candidates[:max_calls]

    zone_by_id = {z.id: z for z in zones}
    candidates = [s for s in candidates if s.zone_id in zone_by_id]
    candidates.sort(key=lambda s: s.best_frame)
    delay = max(0, int(cfg.lens.get("delay_ms", 300))) / 1000.0
    lens_lang = cfg.lens.get("ocr_language") or None

    def tick(done: int, total: int, msg: str = "") -> None:
        if progress is not None:
            progress("cleanup", done, total, msg)

    def check_cancel() -> None:
        if is_cancelled is not None and is_cancelled():
            raise ExtractionCancelled()

    total = len(candidates)
    tick(0, total, tr("Checking language…"))

    from qiroocr.extraction.timeline import AvCapture
    cap = AvCapture(video_path)
    if not cap.isOpened():
        _flag_all(candidates, report)
        report.note = tr("Could not reopen the video for cleanup; lines were only flagged.")
        return report

    tmp_dir = Path(tempfile.mkdtemp(prefix="vse_clean_"))
    client = LensClient(cfg)
    abort_after = max(1, int(cfg.lens.get("abort_after_failures", 3)))
    failures = 0
    done_upto = 0

    try:
        try:
            client.ping()
        except LensUnavailable as exc:
            _flag_all(candidates, report, str(exc))
            report.note = trf(
                "Google Lens unavailable ({}); suspicious lines were flagged but nothing was deleted.",
                exc,
            )
            return report

        for i, sub in enumerate(candidates, start=1):
            check_cancel()
            done_upto = i
            crop = crop_for(cap, sub, zone_by_id[sub.zone_id], cfg.lens)
            if crop is None:
                _flag(sub, report, tr("Could not read that video frame."))
                continue

            png = tmp_dir / f"clean_{sub.zone_id}_{sub.best_frame}.png"
            if not cv2.imwrite(str(png), crop):
                _flag(sub, report, tr("Could not write the temporary crop."))
                continue

            prev_hits = getattr(client, "cache_hits", 0)
            try:
                text = (client.ocr(png, lens_lang) or "").strip()
                report.calls += 1
                failures = 0
            except LensUnavailable as exc:
                failures += 1
                # Without a Lens response, flag the line for review and leave it pending
                # for retry rather than discarding it.
                _flag(sub, report, str(exc))
                if failures >= abort_after:
                    for rest in candidates[i:]:
                        _flag(rest, report, str(exc), pending=True)
                    report.note = (report.note + " " if report.note else "") + trf(
                        "Cleanup stopped after {} consecutive Lens errors: {} — {} were left unchecked.",
                        failures,
                        exc,
                        len(candidates) - i,
                    )
                    done_upto = len(candidates)
                    break
                continue
            finally:
                png.unlink(missing_ok=True)

            is_cache_hit = getattr(client, "cache_hits", 0) > prev_hits
            sub.mark_lens_ok()
            if cfg.validation.get('enabled',True):
                if text:
                    from qiroocr.validation.noise import stage_lens_candidate
                    stage_lens_candidate(sub,text)
                else:
                    sub.validation['lens_empty_response']=True
                    _flag(sub,report)
            else:
                _decide(sub, text, profile, threshold, report)
            tick(i, total, f"{trf('{} removed', len(report.deleted))}, {trf('{} corrected', len(report.changed))}")
            if delay and not is_cache_hit:
                time.sleep(delay)
    except ExtractionCancelled:
        for rest in candidates[done_upto:]:
            _flag(rest, report, tr("Canceled before reaching this line."), pending=True)
        raise
    finally:
        cap.release()
        client.close()
        cleanup_dir(tmp_dir)

    tick(total, total, "")
    if cfg.validation.get('enabled',True):
        targets={key:[s for s in rows if not s.deleted and s.validation_status=='pending' and s.validation.get('lens_proposal')] for key,rows in by_zone.items()}
        if any(targets.values()):
            validate_all(video_path,zones,targets,cfg,progress,is_cancelled)
            for rows in targets.values():
                for sub in rows:
                    if sub.deleted:report.deleted.append(sub)
                    elif sub.source=='lens' and sub.validation_status=='confirmed':report.changed.append(sub)
                    else:_flag(sub,report)
    if client.retries_used:
        report.note = (report.note + " " if report.note else "") + trf(
            "There were {} retry attempt(s) due to temporary Lens errors.",
            client.retries_used,
        )
    report.note = (report.note + " " if report.note else "") + report.summary()
    return report


def _decide(sub: ExtractedSub, text: str, profile, threshold: float,
            report: CleanupReport) -> None:
    """Apply the Lens response to a suspect line."""
    if not text:
        # Lens found no text: OCR output was noise.
        sub.lens_text = ""
        sub.discard("language")
        sub.flagged = ""
        report.deleted.append(sub)
        return

    sub.lens_text = text
    if language.belongs(text, profile, threshold):
        # Lens found expected-language text: use this reading.
        if text != sub.paddle_text:
            sub.use_source("lens")
            report.changed.append(sub)
        else:
            sub.source = "lens"
        sub.flagged = ""
        return

    # Both engines see another script, so the text may be real (e.g. a sign or name).
    # Keep it and flag it for user review.
    sub.flagged = "Language mismatch"
    report.flagged.append(sub)


def _flag(sub: ExtractedSub, report: CleanupReport, error: str = "",
          pending: bool = False) -> None:
    sub.flagged = "Language mismatch"
    if error:
        sub.mark_lens_failed(error, pending=pending)
    if sub not in report.flagged:
        report.flagged.append(sub)


def _flag_all(subs: list[ExtractedSub], report: CleanupReport, error: str = "") -> None:
    for sub in subs:
        _flag(sub, report, error, pending=True)
