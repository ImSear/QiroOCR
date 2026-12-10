"""Smooth video scrubbing tests (no UI thread blocking, stale request cancellation, GOP cache, and benchmark)."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from qiroocr import main_window as mw
from qiroocr.playback import AsyncPreviewReader


_APP = None


def _app() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication(sys.argv)
    return _APP


def _make_clip(path: Path, frames: int = 120, size: tuple[int, int] = (1280, 720), fps: float = 25.0) -> None:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.putText(frame, f"F{i}", (60, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()


def test_scrub_no_main_thread_block_and_drops_stale_requests() -> None:
    _app()
    orig_offer = mw.MainWindow._offer_session
    mw.MainWindow._offer_session = lambda self: None
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            vp = Path(tmp) / "clip.mp4"
            _make_clip(vp, frames=120, size=(1280, 720))

            win = mw.MainWindow(config_path=Path(tmp) / "cfg.json")
            win.resize(1280, 760)
            win.show()
            cap = mw.AvCapture(str(vp))
            win._adopt_video(str(vp), cap)

            while win._preview_reader is not None and not win._preview_reader._opened:
                _app().processEvents()
                time.sleep(0.01)

            # Verify main thread never calls cap.read() while scrubbing.
            sync_reads = [0]
            orig_read = cap.read

            def spy_read(*a, **kw):
                sync_reads[0] += 1
                return orig_read(*a, **kw)

            cap.read = spy_read

            win._slider.setSliderDown(True)
            step_ms = []
            for f in (10, 30, 50, 70, 90, 110):
                t0 = time.perf_counter()
                win._slider.setValue(f)
                _app().processEvents()
                step_ms.append((time.perf_counter() - t0) * 1000.0)
            assert sync_reads[0] == 0
            assert max(step_ms) < 50.0

            # On slider release, refine strictly to the final requested frame (110).
            win._slider.setSliderDown(False)
            win._slider.sliderReleased.emit()
            for _ in range(120):
                _app().processEvents()
                if win._preview_reader.get_cached(110, allow_draft=False) is not None:
                    break
                time.sleep(0.01)
            assert win._preview_reader.get_cached(110, allow_draft=False) is not None
            assert sync_reads[0] == 0

            # Dropping stale requests in AsyncPreviewReader must deliver the latest target.
            delivered: list[tuple[int, bool]] = []
            reader2 = AsyncPreviewReader(vp, on_frame=lambda idx, _b, _w, _h, ex: delivered.append((idx, ex)))
            try:
                while not reader2._opened:
                    time.sleep(0.005)
                for target in (15, 45, 75, 105):
                    reader2.request(target, exact=False)
                for _ in range(100):
                    if reader2.get_scrub_cached(105) is not None:
                        break
                    time.sleep(0.01)
                assert reader2.get_scrub_cached(105) is not None
                assert reader2.latest_request()[0] == 105
            finally:
                reader2.close()
            win.close()
    finally:
        mw.MainWindow._offer_session = orig_offer


def benchmark_scrub(video_path: Path) -> dict[str, float]:
    app = _app()
    orig_offer = mw.MainWindow._offer_session
    mw.MainWindow._offer_session = lambda self: None
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            win = mw.MainWindow(config_path=Path(tmp) / "cfg.json")
            win.resize(1360, 840)
            win.show()
            win._adopt_video(str(video_path), mw.AvCapture(str(video_path)))
            while win._preview_reader is not None and not win._preview_reader._opened:
                app.processEvents()
                time.sleep(0.01)

            n = win._frames
            ui_ms = []
            displayed = [0]
            orig_set = win.frame_view.set_frame

            def counted(bgr, video_size=None):
                displayed[0] += 1
                return orig_set(bgr, video_size)

            win.frame_view.set_frame = counted
            win._slider.setSliderDown(True)
            for i in range(25):
                idx = int(n * (0.1 + 0.8 * i / 24.0))
                t0 = time.perf_counter()
                win._slider.setValue(idx)
                app.processEvents()
                ui_ms.append((time.perf_counter() - t0) * 1000.0)
                time.sleep(0.016)
                app.processEvents()
            win._slider.setSliderDown(False)
            win._slider.sliderReleased.emit()
            t_rel = time.perf_counter()
            for _ in range(300):
                app.processEvents()
                if win._preview_reader.get_cached(int(n * 0.9), allow_draft=False) is not None:
                    break
                time.sleep(0.005)
            rel_ms = (time.perf_counter() - t_rel) * 1000.0
            win.close()
            return {
                "ui_mean_ms": sum(ui_ms) / len(ui_ms),
                "ui_max_ms": max(ui_ms),
                "displayed": float(displayed[0]),
                "release_exact_ms": rel_ms,
            }
    finally:
        mw.MainWindow._offer_session = orig_offer


if __name__ == "__main__":
    env_video = os.environ.get("QIRO_TEST_VIDEO", "").strip()
    if env_video and Path(env_video).exists():
        candidate = Path(env_video)
        if candidate.exists():
            stats = benchmark_scrub(candidate)
            print(candidate.name, stats)
