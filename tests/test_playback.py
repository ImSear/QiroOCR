"""Subtitle overlay tracks video playback position, plus transport controls."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from qiroocr.extraction.pipeline import VideoInfo
from qiroocr.extraction.runner import ExtractionResult
from qiroocr.main_window import MainWindow
from qiroocr.models import ExtractedSub, Preset, StyleSpec, Zone

FAILURES: list[str] = []
_APP = QApplication.instance() or QApplication(sys.argv)


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
        assert condition, label


def make_video(path: Path, frames: int = 200, fps: float = 25.0) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(frames):
        frame = np.full((180, 320, 3), 30, np.uint8)
        cv2.putText(frame, str(i), (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def temp_dir():
    """Windows locks the .mp4 while OpenCV holds a handle: ignore cleanup errors."""
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def build(tmp: Path) -> tuple[MainWindow, list[ExtractedSub], Preset]:
    video = tmp / "clip.mp4"
    make_video(video)

    win = MainWindow(config_path=tmp / "config.json")
    dialogue = Zone(id="z1", name="Dialogues", x=0, y=120, w=320, h=60,
                    style=StyleSpec(name="Dialogues", alignment=2, size=30))
    song = Zone(id="z2", name="Songs", x=0, y=0, w=320, h=50,
                style=StyleSpec(name="Songs", alignment=8, size=24))
    preset = Preset(id="p1", name="P", video_width=320, video_height=180,
                    zones=[dialogue, song])
    win.cfg.presets = [preset]
    win.cfg.data["active_preset_id"] = preset.id
    win._reload_presets(preset.id)
    win._load_video(str(video))

    def sub(zone_id, zone_name, style, text, a, b):
        return ExtractedSub(zone_id=zone_id, zone_name=zone_name, style_name=style,
                            frame_start=a, frame_end=b, text=text, confidence=0.9,
                            best_frame=a)

    subs = [
        sub("z1", "Dialogues", "Dialogues", "hello", 10, 30),
        sub("z2", "Songs", "Songs", "la la la", 20, 60),   # overlaps previous line
        sub("z1", "Dialogues", "Dialogues", "bye", 100, 130),
    ]
    info = VideoInfo(path=str(video), fps=25.0, width=320, height=180, num_frames=200)
    win._result = ExtractionResult(info=info,
                                   by_zone={"z1": [subs[0], subs[2]], "z2": [subs[1]]})
    win._refresh_results()
    return win, subs, preset


def test_overlay_follows_video() -> None:
    print("\n[overlay follows playback position]")
    with temp_dir() as tmp:
        win, subs, _preset = build(Path(tmp))
        win.results._overlay_check.setChecked(True)

        # Moving frame updates overlay automatically even without table selection.
        win.results.table.clearSelection()
        win._seek_frame(15)
        texts = [i.text for i in win.frame_view._overlay]
        check(texts == ["hello"], f"frame 15 displays dialogue: {texts}")

        win._seek_frame(25)
        texts = sorted(i.text for i in win.frame_view._overlay if not i.ghost)
        check(texts == ["hello", "la la la"],
              f"overlapping zones render together: {texts}")

        win._seek_frame(70)
        check(win.frame_view._overlay == [],
              "empty gap renders no overlay")

        win._seek_frame(110)
        texts = [i.text for i in win.frame_view._overlay]
        check(texts == ["bye"], f"later frame displays next subtitle: {texts}")

        # Each subtitle renders using its own zone style.
        win._seek_frame(25)
        by_text = {i.text: (i.style.alignment, i.style.size)
                   for i in win.frame_view._overlay}
        check(by_text.get("hello") == (2, 30), f"dialogue bottom/30px: {by_text}")
        check(by_text.get("la la la") == (8, 24), "song top/24px")

        # Exactly one item has primary editing handles.
        primaries = [i for i in win.frame_view._overlay if i.primary]
        check(len(primaries) == 1, f"exactly one primary editable item: {len(primaries)}")
        win.close()


def test_overlay_follows_selection() -> None:
    print("\n[table selection picks primary editable subtitle]")
    with temp_dir() as tmp:
        win, subs, _preset = build(Path(tmp))
        win.results._overlay_check.setChecked(True)

        # Selecting song seeks to frame 20 where dialogue also overlaps; song is editable.
        win.results.select_sub(subs[1])
        primary = next((i for i in win.frame_view._overlay if i.primary), None)
        check(primary is not None and primary.text == "la la la",
              f"selected item takes primary focus: {None if not primary else primary.text}")
        check(win._slider.value() == 20, f"seek jumps to frame 20: {win._slider.value()}")
        win.close()


def test_navigation() -> None:
    print("\n[navigation]")
    with temp_dir() as tmp:
        win, subs, _preset = build(Path(tmp))

        win._seek_frame(0)
        win._step(1)
        check(win._slider.value() == 1, "steps forward one frame")
        win._step(-1)
        check(win._slider.value() == 0, "steps backward one frame")

        win._nudge(2.0)
        check(win._slider.value() == 50, f"nudges 2 s = 50 frames: {win._slider.value()}")

        win._seek_frame(0)
        win._jump_sub(1)
        check(win._slider.value() == 10, f"next jumps to first line start: {win._slider.value()}")
        win._jump_sub(1)
        check(win._slider.value() == 20, "jumps to next line start")
        win._jump_sub(-1)
        check(win._slider.value() == 10, "prev returns to previous line")

        win._seek_frame(199)
        before = win._slider.value()
        win._jump_sub(1)
        check(win._slider.value() == before, "next at end is a safe no-op")

        # Frame bounds are respected.
        win._seek_frame(0)
        win._step(-1)
        check(win._slider.value() == 0, "clamps at frame 0")
        win._seek_frame(199)
        win._step(1)
        check(win._slider.value() == 199, "clamps at last frame")
        win.close()


def test_playback() -> None:
    print("\n[playback]")
    with temp_dir() as tmp:
        win, _subs, _preset = build(Path(tmp))
        win._seek_frame(5)

        # Playback follows wall clock: fake clock advances cleanly.
        clock = [1000.0]
        win._clock = lambda: clock[0]

        def tick(frames=1.0):
            clock[0] += frames / win._fps
            win._on_play_tick()

        win._toggle_play()
        check(win._play_timer.isActive(), "starts timer")
        check(win._nav_btns["play"].text() == "⏸", "play button shows pause symbol")

        tick()
        tick()
        check(win._slider.value() == 7, f"advances frame by frame: {win._slider.value()}")

        # If wall clock runs ahead, catches up without slow-motion drift.
        tick(3)
        check(win._slider.value() == 10, f"catches up cleanly: {win._slider.value()}")
        win._on_play_tick()
        check(win._slider.value() == 10, "no advance when zero time elapsed")
        win._toggle_play()
        win._seek_frame(7)
        win._toggle_play()
        tick()
        tick()
        check(win._slider.value() == 9, f"pause/resume resumes 1 frame per tick: {win._slider.value()}")

        win._toggle_play()
        check(not win._play_timer.isActive(), "stops timer")
        check(win._nav_btns["play"].text() == "▶", "play button shows play symbol")

        # Manual seek/step pauses playback.
        win._toggle_play()
        win._step(1)
        check(not win._play_timer.isActive(), "manual step pauses playback")

        # Auto-stops at end of clip.
        win._seek_frame(198)
        win._set_playing(True)
        for _ in range(5):
            tick()
        check(not win._play_timer.isActive(), "stops automatically at end of video")
        win.close()


def test_seek_slider() -> None:
    print("\n[seek slider click and drag]")
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    with temp_dir() as tmp:
        win, _subs, _preset = build(Path(tmp))
        win.show()
        QApplication.processEvents()

        sl = win._slider
        sl.setRange(0, 1000)
        sl.setValue(0)
        QApplication.processEvents()
        width = sl.width()
        check(width > 50, f"slider has usable width: {width}")

        def press(x: float) -> None:
            sl.mousePressEvent(QMouseEvent(
                QEvent.Type.MouseButtonPress, QPointF(x, sl.height() / 2),
                Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier))

        def move(x: float) -> None:
            sl.mouseMoveEvent(QMouseEvent(
                QEvent.Type.MouseMove, QPointF(x, sl.height() / 2),
                Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier))

        press(width * 0.5)
        check(abs(sl.value() - 500) <= 20,
              f"clicking midpoint jumps to ~500: {sl.value()}")
        check(sl.isSliderDown(), "handle stays grabbed so dragging works")

        move(width * 0.75)
        check(abs(sl.value() - 750) <= 20,
              f"dragging tracks mouse position: {sl.value()}")

        press(width * 0.1)
        check(abs(sl.value() - 100) <= 20, f"clicking another point jumps directly: {sl.value()}")
        win.close()


def test_typing_guard() -> None:
    print("\n[typing does not trigger transport shortcuts]")
    with temp_dir() as tmp:
        win, _subs, _preset = build(Path(tmp))
        win.show()
        QApplication.processEvents()

        calls = []
        guarded = win._unless_typing(lambda: calls.append(1))

        guarded()
        check(len(calls) == 1, "shortcut runs when focus is not on text input")

        card = win.zone_panel._cards["z1"]
        card._name.setFocus()
        QApplication.processEvents()
        guarded()
        check(len(calls) == 1, "ignored while typing a zone name")

        # Space toggles focused checkbox rather than playback.
        space = win._unless_typing(lambda: calls.append(1), "Space")
        win.results._overlay_check.setFocus()
        QApplication.processEvents()
        space()
        check(len(calls) == 1, "Space lets checkbox handle key")

        # Arrows navigate inside table rather than stepping video.
        arrow = win._unless_typing(lambda: calls.append(1), "Right")
        win.results.table.setFocus()
        QApplication.processEvents()
        arrow()
        check(len(calls) == 1, "arrows navigate table when focused")

        # Ctrl+Right still jumps subtitles even inside table.
        jump = win._unless_typing(lambda: calls.append(1), "Ctrl+Right")
        jump()
        check(len(calls) == 2, "Ctrl+Right works inside table")
        win.close()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_overlay_follows_video()
    test_overlay_follows_selection()
    test_navigation()
    test_playback()
    test_seek_slider()
    test_typing_guard()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
