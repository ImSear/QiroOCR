"""Background threads that keep the window responsive."""
from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QThread, Signal

from qiroocr import crashlog
from qiroocr.config import AppConfig
from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.extraction.runner import run_extraction
from qiroocr.extraction.sign_scanner import ensure_signs_for_result
from qiroocr.i18n import tr
from qiroocr.models import Preset


def _format_worker_error(exc: Exception) -> str:
    if isinstance(exc, UnicodeDecodeError) and isinstance(exc.object, (bytes, bytearray)):
        decoded = bytes(exc.object).decode("cp1252", errors="replace").strip()
        return f"UnicodeDecodeError (cp1252): {decoded}"
    return f"{type(exc).__name__}: {exc}"


def _report_worker_error(title: str, exc: Exception) -> str:
    msg = _format_worker_error(exc)
    crashlog.write(title, f"{msg}\n\n{traceback.format_exc()}")
    return msg


class VideoLoadWorker(QThread):
    """Index timestamps and prepare the first preview without blocking Qt."""

    progress = Signal(str, float, float)
    finished_ok = Signal(str, object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def cancel(self) -> None:
        self.requestInterruption()

    def run(self) -> None:
        import cv2
        from qiroocr.extraction.timeline import AvCapture

        cap = None
        try:
            cap = AvCapture(
                self.path,
                is_cancelled=self.isInterruptionRequested,
                progress=self.progress.emit,
            )
            if self.isInterruptionRequested():
                raise ExtractionCancelled()
            self.progress.emit(tr("Preparing preview"), 0, 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 3)
            ok, frame = cap.read()
            if not ok:
                raise IOError(tr("Could not decode the preview"))
            if self.isInterruptionRequested():
                raise ExtractionCancelled()
        except ExtractionCancelled:
            if cap is not None:
                cap.release()
            self.cancelled.emit()
        except Exception as exc:
            if cap is not None:
                cap.release()
            self.failed.emit(_report_worker_error(type(self).__name__, exc))
        else:
            self.finished_ok.emit(self.path, cap, frame)


class ExtractWorker(QThread):
    """Run the full extraction (OCR, merging, and Lens) outside the UI thread."""

    progress = Signal(str, int, int, str)   # phase, done, total, message
    finished_ok = Signal(object)            # ExtractionResult
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        video_path: str,
        preset: Preset,
        cfg: AppConfig,
        resume: object | None = None,
        signs_override: dict | None = None,
    ) -> None:
        super().__init__()
        self._video_path = video_path
        # Use snapshots so UI changes do not affect an extraction in progress.
        self._preset = Preset.from_dict(preset.to_dict())
        self._cfg = AppConfig(cfg.to_dict(), [])
        if signs_override:
            self._cfg.signs.update(signs_override)
        self._resume = resume
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        from qiroocr.session import SessionSaver

        saver = SessionSaver(self._video_path, self._preset, self._cfg, self._resume)
        try:
            result = run_extraction(
                self._video_path,
                self._preset,
                self._cfg,
                progress=self._emit_progress,
                is_cancelled=self.is_cancelled,
                saver=saver,
            )
            ensure_signs_for_result(
                self._video_path,
                result,
                self._preset,
                self._cfg,
                progress=self._emit_progress,
                is_cancelled=self.is_cancelled,
            )
        except ExtractionCancelled:
            saver.flush()
            self.cancelled.emit()
        except Exception as exc:
            saver.flush()
            self.failed.emit(_report_worker_error(type(self).__name__, exc))
        else:
            self.finished_ok.emit(result)

    def _emit_progress(self, phase: str, done: int, total: int, msg: str) -> None:
        self.progress.emit(phase, done, total, msg)


class CleanupWorker(QThread):
    """Rerun language cleanup on results already in memory.

    Modifies the table's ``ExtractedSub`` objects in place. Copies configuration
    so edits to settings do not alter a pass in progress.
    """

    progress = Signal(str, int, int, str)
    finished_ok = Signal(object)      # CleanupReport
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self, video_path: str, zones: list, by_zone: dict, cfg: AppConfig
    ) -> None:
        super().__init__()
        self._video_path = video_path
        self._zones = zones
        self._by_zone = by_zone
        self._cfg = AppConfig(cfg.to_dict(), [])
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        try:
            from qiroocr.cleanup.runner import clean_by_language

            report = clean_by_language(
                self._video_path,
                self._zones,
                self._by_zone,
                self._cfg,
                progress=self.progress.emit,
                is_cancelled=self.is_cancelled,
            )
        except ExtractionCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(_report_worker_error(type(self).__name__, exc))
        else:
            self.finished_ok.emit(report)


class LensRetryWorker(QThread):
    """Retry Lens only for lines that received no response.

    Reuses ``refine_low_confidence`` with ``only=…`` and modifies table items.
    """

    progress = Signal(str, int, int, str)
    finished_ok = Signal(int, str)    # resolved lines, notice
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        video_path: str,
        zones: list,
        by_zone: dict,
        targets: list,
        cfg: AppConfig,
    ) -> None:
        super().__init__()
        self._video_path = video_path
        self._zones = zones
        self._by_zone = by_zone
        self._targets = targets
        self._cfg = AppConfig(cfg.to_dict(), [])
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        try:
            from qiroocr.lens.refine import refine_low_confidence

            before = len(self._targets)
            _calls, note = refine_low_confidence(
                self._video_path,
                self._zones,
                self._by_zone,
                self._cfg,
                progress=self.progress.emit,
                is_cancelled=self.is_cancelled,
                only=self._targets,
            )
            solved = before - sum(1 for s in self._targets if s.needs_lens_retry())
        except ExtractionCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(_report_worker_error(type(self).__name__, exc))
        else:
            self.finished_ok.emit(solved, note)


class LensTestWorker(QThread):
    """Test the Lens connection without freezing the settings dialog."""

    done = Signal(bool, str)

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self._cfg = AppConfig(cfg.to_dict(), [])

    def run(self) -> None:
        try:
            from qiroocr.lens.client import diagnose

            ok, message = diagnose(self._cfg)
        except Exception as exc:
            ok, message = False, _report_worker_error(type(self).__name__, exc)
        self.done.emit(ok, message)


class AutoZoneWorker(QThread):
    """Runs fast automatic dialogue zone detection on a background thread."""

    progress = Signal(str, int, int, str)
    done = Signal(list, float)
    failed = Signal(str)

    def __init__(
        self, video_path: str, *, sample_count: int = 22, device: str = "auto"
    ) -> None:
        super().__init__()
        self._video_path = str(video_path)
        self._sample_count = int(sample_count)
        self._device = str(device or "auto")
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        import time

        t0 = time.perf_counter()
        try:
            from qiroocr.extraction.auto_zone import detect_dialogue_zones

            zones = detect_dialogue_zones(
                self._video_path,
                sample_count=self._sample_count,
                device=self._device,
                is_cancelled=self._cancel.is_set,
                progress=lambda phase, cur, total, msg="": self.progress.emit(
                    str(phase), int(cur), int(total), str(msg)
                ),
            )
            self.done.emit(zones, time.perf_counter() - t0)
        except InterruptedError:
            self.failed.emit("cancelled")
        except Exception as exc:
            self.failed.emit(_report_worker_error(type(self).__name__, exc))
