"""Headless GUI tests: window creation and live zone mouse/keyboard editing.

Verifies that a placed zone remains interactive (dragging body, resizing handles, fine
keyboard nudges/resizes) and that zone panel inputs stay synchronized with the canvas.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from qiroocr.config import AppConfig
from qiroocr.frame_view import FrameView
from qiroocr.models import Preset, StyleSpec, Zone
from qiroocr.style_dialog import StyleDialog
from qiroocr.zone_panel import ZonePanel

FAILURES: list[str] = []
W, H = 640, 360
_APP = QApplication.instance() or QApplication(sys.argv)


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
        assert condition, label


def make_video(path: Path, frames: int = 60) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H))
    for i in range(frames):
        frame = np.full((H, W, 3), 30, np.uint8)
        cv2.putText(frame, f"F{i}", (40, 300), cv2.FONT_HERSHEY_SIMPLEX, 2,
                    (255, 255, 255), 3)
        writer.write(frame)
    writer.release()


def press(widget, x: int, y: int) -> None:
    _send(widget, QEvent.Type.MouseButtonPress, x, y, Qt.MouseButton.LeftButton)


def move(widget, x: int, y: int) -> None:
    _send(widget, QEvent.Type.MouseMove, x, y, Qt.MouseButton.NoButton)


def release(widget, x: int, y: int) -> None:
    _send(widget, QEvent.Type.MouseButtonRelease, x, y, Qt.MouseButton.LeftButton)


def _send(widget, kind, x: int, y: int, button) -> None:
    event = QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


def key(widget, code, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
    QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, code, modifiers))


def make_view() -> tuple[FrameView, Zone]:
    """Canvas sized identically to the video frame: scale 1, screen coords == video coords."""
    view = FrameView()
    view.resize(W, H)
    view.set_frame(np.full((H, W, 3), 60, np.uint8))
    zone = Zone(name="Z", x=100, y=200, w=200, h=60)
    view.set_zones([zone])
    view.set_selected(zone.id)
    return view, zone


def test_create_by_drag() -> None:
    print("\n[creating a zone by dragging]")
    view, _ = make_view()
    view.set_zones([])
    created: list[tuple] = []
    view.zone_created.connect(lambda *a: created.append(a))

    check(view.begin_add() is True, "enters add mode")
    press(view, 50, 100)
    move(view, 250, 160)
    release(view, 250, 160)

    check(len(created) == 1, "emits created zone rectangle")
    if created:
        check(created[0] == (50, 100, 200, 60), f"matches drawn rectangle: {created[0]}")
    check(view.is_adding() is False, "add mode exits automatically on release")


def test_move_after_placed() -> None:
    print("\n[moving a placed zone]")
    view, zone = make_view()
    edited: list[str] = []
    view.zone_edited.connect(edited.append)

    press(view, 200, 230)          # inside the zone body
    move(view, 230, 210)
    release(view, 230, 210)

    check((zone.x, zone.y) == (130, 180), f"moved +30/-20: {(zone.x, zone.y)}")
    check((zone.w, zone.h) == (200, 60), "size stays unchanged while moving")
    check(edited == [zone.id], "emits zone_edited once on release")


def test_resize_handles() -> None:
    print("\n[resizing via handles]")
    view, zone = make_view()

    press(view, 300, 260)          # bottom-right corner
    move(view, 360, 300)
    release(view, 360, 300)
    check((zone.x, zone.y, zone.w, zone.h) == (100, 200, 260, 100),
          f"BR handle expands width and height: {zone.rect()}")

    view2, zone2 = make_view()
    press(view2, 100, 200)         # top-left corner
    move(view2, 80, 190)
    release(view2, 80, 190)
    check((zone2.x, zone2.y, zone2.w, zone2.h) == (80, 190, 220, 70),
          f"TL handle moves origin: {zone2.rect()}")

    view3, zone3 = make_view()
    press(view3, 200, 200)         # top edge: vertical resize only
    move(view3, 260, 170)
    release(view3, 260, 170)
    check((zone3.x, zone3.w) == (100, 200), "top edge preserves X span")
    check((zone3.y, zone3.h) == (170, 90), f"top edge updates Y span: {zone3.rect()}")


def test_clamping() -> None:
    print("\n[zone stays clamped inside frame]")
    view, zone = make_view()
    press(view, 200, 230)
    move(view, -500, -500)         # drag far outside image
    release(view, -500, -500)
    check((zone.x, zone.y) == (0, 0), f"clamped at top-left border: {zone.rect()}")

    view2, zone2 = make_view()
    press(view2, 200, 230)
    move(view2, 5000, 5000)
    release(view2, 5000, 5000)
    check(zone2.x + zone2.w <= W and zone2.y + zone2.h <= H,
          f"clamped at bottom-right border: {zone2.rect()}")


def test_keyboard() -> None:
    print("\n[fine keyboard adjustments]")
    view, zone = make_view()
    key(view, Qt.Key.Key_Right)
    check(zone.x == 101, "Right arrow moves 1 px")
    key(view, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    check(zone.y == 210, "Shift+arrow moves 10 px")
    key(view, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    check(zone.w == 201, "Ctrl+arrow resizes")

    asked: list[str] = []
    view.zone_delete_requested.connect(asked.append)
    key(view, Qt.Key.Key_Delete)
    check(asked == [zone.id], "Del requests deleting selected zone")


def test_selection() -> None:
    print("\n[selecting across multiple zones]")
    view = FrameView()
    view.resize(W, H)
    view.set_frame(np.full((H, W, 3), 60, np.uint8))
    a = Zone(name="A", x=10, y=10, w=100, h=50)
    b = Zone(name="B", x=300, y=200, w=120, h=60)
    view.set_zones([a, b])
    picked: list[str] = []
    view.zone_selected.connect(picked.append)

    press(view, 350, 230)
    release(view, 350, 230)
    check(view.selected_id() == b.id, "clicking B selects B")
    press(view, 50, 30)
    release(view, 50, 30)
    check(view.selected_id() == a.id, "clicking A selects A")
    press(view, 600, 340)
    release(view, 600, 340)
    check(view.selected_id() == "", "clicking empty space clears selection")
    check(picked[-1] == "", "emits empty selection id")


def test_panel_sync() -> None:
    print("\n[zone panel synced with model]")
    preset = Preset(name="P", zones=[
        Zone(name="Dialogues", x=10, y=20, w=100, h=40, style=StyleSpec(name="Dialogues")),
        Zone(name="Signs", x=0, y=0, w=80, h=30, style=StyleSpec(name="Signs")),
    ])
    panel = ZonePanel()
    panel.set_preset(preset)
    changed: list[str] = []
    panel.zone_changed.connect(changed.append)

    card = panel._cards[preset.zones[0].id]
    card._spins["x"].setValue(250)
    check(preset.zones[0].x == 250, "editing X in panel moves zone")
    check(changed and changed[-1] == preset.zones[0].id, "notifies canvas/save")

    # Reverse direction: canvas moves zone and panel reflects without re-emitting.
    changed.clear()
    preset.zones[0].y = 777
    panel.refresh_zone(preset.zones[0].id, only_rect=True)
    check(card._spins["y"].value() == 777, "panel reflects canvas drag")
    check(changed == [], "refresh emits no spurious change")

    check(card._times_row.isVisibleTo(card) is False, "times hidden under global time")
    card._global_time.setChecked(False)
    check(preset.zones[0].use_global_time is False, "zone can switch to custom range")
    check(card._times_row.isVisibleTo(card), "custom time editors appear")


def test_style_dialog() -> None:
    print("\n[style dialog]")
    style = StyleSpec(name="Signs", size=48, alignment=8, primary="#00AEFF")
    dialog = StyleDialog(style, "Signs")
    result = dialog.get_style()
    check(result.name == "Signs", "loads name")
    check(result.size == 48, "loads font size")
    check(result.alignment == 8, "loads alignment")
    check(result.primary.upper() == "#00AEFF", "loads color")

    dialog._size.setValue(72)
    dialog._align_group.button(2).setChecked(True)
    updated = dialog.get_style()
    check(updated.size == 72 and updated.alignment == 2, "collects edits")


def test_main_window() -> None:
    print("\n[main window with loaded video]")
    from qiroocr.main_window import MainWindow

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        video = tmp_path / "clip.mp4"
        make_video(video)
        cfg_path = tmp_path / "config.json"

        window = MainWindow(config_path=cfg_path)   # isolated config, not user config
        window.show()

        window._load_video(str(video))
        check(window._video_path == str(video), "loads video")
        check(window.frame_view.has_frame(), "displays first frame")
        check(window.frame_view.video_size() == (W, H), f"detects {W}x{H}")
        check(window._extract_btn.isEnabled() is False, "extract disabled with no zones")

        window._start_add_zone()
        window._on_zone_created(50, 300, 500, 50)
        preset = window.cfg.active_preset()
        check(preset is not None and len(preset.zones) == 1, "creates preset and zone")
        check(window._extract_btn.isEnabled(), "extract enabled once zone exists")

        zone = preset.zones[0]
        window._duplicate_zone(zone.id)
        check(len(preset.zones) == 2, "duplicates zone")
        check(preset.zones[1].color != zone.color, "duplicate receives distinct color")
        check(preset.zones[1].style.ass_name() != zone.style.ass_name(),
              "duplicate receives distinct ASS style name")

        # Renaming zone from panel keeps ASS style name in sync.
        card = window.zone_panel._cards[zone.id]
        card._name.setText("Dialogues")
        card._on_name("Dialogues")
        check(zone.name == "Dialogues", "zone renamed from panel")
        check(zone.style.ass_name() == "Dialogues",
              f"style follows zone rename: {zone.style.ass_name()}")

        window.cfg.save(cfg_path)
        again = AppConfig.load(cfg_path)
        check(len(again.active_preset().zones) == 2, "zones persist across reload")
        check(again.active_preset().zones[0].style.ass_name() == "Dialogues",
              "style name persists too")
        window.close()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_create_by_drag()
    test_move_after_placed()
    test_resize_handles()
    test_clamping()
    test_keyboard()
    test_selection()
    test_panel_sync()
    test_style_dialog()
    test_main_window()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
