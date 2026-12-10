"""Playback: accurate BGR888 colors and real wall-clock pacing in the main window."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication([])


def test_frameview_bgr_and_buffer_independence() -> None:
    from qiroocr.frame_view import FrameView

    view = FrameView()
    view.resize(64, 64)
    frame = np.zeros((4, 4, 3), np.uint8)
    frame[:] = (255, 0, 0)          # BGR: pure blue
    view.set_frame(frame)
    pixel = view._qimg.pixelColor(1, 1)
    assert (pixel.red(), pixel.green(), pixel.blue()) == (0, 0, 255), f"rgb={(pixel.red(), pixel.green(), pixel.blue())}"
    frame[:] = 0
    pixel = view._qimg.pixelColor(1, 1)
    assert pixel.blue() == 255


def test_playback_wallclock_speed() -> None:
    app = QApplication.instance() or QApplication([])
    env_video = os.environ.get("QIRO_TEST_VIDEO", "").strip()
    if not env_video or not Path(env_video).exists():
        return
    presentes = [Path(env_video)]
    from qiroocr import main_window as mw

    orig_offer = mw.MainWindow._offer_session
    mw.MainWindow._offer_session = lambda self: None
    try:
        for video in presentes:
            ventana = mw.MainWindow(config_path=Path(tempfile.mkdtemp()) / "config.json")
            ventana.resize(1280, 800)
            ventana.show()
            ventana._adopt_video(str(video), mw.AvCapture(str(video)))
            ventana._slider.setValue(1500)
            app.processEvents()
            ventana._show_current_frame()
            inicio, fps = ventana._slider.value(), ventana._fps
            ventana._set_playing(True)
            t0 = time.perf_counter()
            QTimer.singleShot(4000, app.quit)
            app.exec()
            dt = time.perf_counter() - t0
            avance = ventana._slider.value() - inicio
            ventana._set_playing(False)
            velocidad = avance / dt / fps
            ventana.close()
            assert velocidad >= 0.95, f"{video.name}: velocidad {velocidad * 100:.0f}% < 95%"
            assert velocidad <= 1.05, f"{video.name}: velocidad {velocidad * 100:.0f}% > 105%"
    finally:
        mw.MainWindow._offer_session = orig_offer


if __name__ == "__main__":
    fallos = []
    for fn in (test_frameview_bgr_and_buffer_independence, test_playback_wallclock_speed):
        try:
            fn()
            print(f"  OK    {fn.__name__}")
        except AssertionError as exc:
            print(f"  FALLA {fn.__name__}: {exc}")
            fallos.append(fn.__name__)
    print()
    print("TODO OK" if not fallos else "FALLAN: " + ", ".join(fallos))
    sys.exit(1 if fallos else 0)
