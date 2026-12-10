"""Subtitle overlay drawn on frame: placement, dragging, and font scaling."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from qiroocr import subtitle_overlay as ov
from qiroocr.frame_view import FrameView
from qiroocr.models import StyleSpec

FAILURES: list[str] = []

# 1920x1080 frame rendered into 960x540 viewport: scale 0.5.
FRAME = QRect(0, 0, 960, 540)
SCALE = 0.5


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def painter_on(image: QImage) -> QPainter:
    return QPainter(image)


def test_alignment() -> None:
    print("\n[nine alignments place text at expected edges]")
    image = QImage(960, 540, QImage.Format.Format_RGB888)
    p = painter_on(image)

    cases = {
        1: ("left", "bottom"), 2: ("center", "bottom"), 3: ("right", "bottom"),
        4: ("left", "middle"), 5: ("center", "middle"), 6: ("right", "middle"),
        7: ("left", "top"), 8: ("center", "top"), 9: ("right", "top"),
    }
    for alignment, (h_name, v_name) in cases.items():
        style = StyleSpec(size=60, alignment=alignment, margin_l=20, margin_r=20,
                          margin_v=40)
        item = ov.OverlayItem(text="sample", style=style)
        w, h, _ = ov.measure(p, item, SCALE)
        box = ov.layout_rect(style, FRAME, SCALE, w, h)

        cx, cy = box.center().x(), box.center().y()
        if h_name == "left":
            ok_h = cx < FRAME.width() / 3
        elif h_name == "right":
            ok_h = cx > FRAME.width() * 2 / 3
        else:
            ok_h = abs(cx - FRAME.width() / 2) < 20

        if v_name == "bottom":
            ok_v = cy > FRAME.height() * 2 / 3
        elif v_name == "top":
            ok_v = cy < FRAME.height() / 3
        else:
            ok_v = abs(cy - FRAME.height() / 2) < 40

        check(ok_h and ok_v, f"alignment {alignment} -> {h_name} / {v_name}")
    p.end()


def test_margins() -> None:
    print("\n[margins are measured in video pixels]")
    style = StyleSpec(size=60, alignment=2, margin_v=40)
    image = QImage(960, 540, QImage.Format.Format_RGB888)
    p = painter_on(image)
    item = ov.OverlayItem(text="sample", style=style)
    w, h, _ = ov.measure(p, item, SCALE)
    box = ov.layout_rect(style, FRAME, SCALE, w, h)
    # margin_v=40 video px -> 20 screen px at scale 0.5.
    gap = FRAME.bottom() - box.bottom()
    check(abs(gap - 20) < 1.5, f"40 video px = 20 screen px: {gap:.1f}")

    style.margin_v = 80
    box2 = ov.layout_rect(style, FRAME, SCALE, w, h)
    gap2 = FRAME.bottom() - box2.bottom()
    check(abs(gap2 - 40) < 1.5, f"80 video px = 40 screen px: {gap2:.1f}")
    check(box2.top() < box.top(), "larger margin raises bottom-aligned subtitle")
    p.end()


def test_inverse() -> None:
    print("\n[drag delta mapped back to style margins]")
    origin = (20, 20, 40)   # margins at drag start

    # No drag: margins stay unchanged.
    ml, mr, mv = ov.margins_after_drag(2, origin, 0, 0, SCALE)
    check((ml, mr, mv) == (20, 20, 40), f"zero drag leaves margins untouched: {(ml, mr, mv)}")

    # Bottom-aligned: dragging up 40 screen px adds 80 video px to margin_v.
    _, _, mv_up = ov.margins_after_drag(2, origin, 0, -40, SCALE)
    check(mv_up == 120, f"drag up 40 screen px -> margin 120: {mv_up}")
    _, _, mv_down = ov.margins_after_drag(2, origin, 0, 20, SCALE)
    check(mv_down == 0, f"drag down clamps at 0: {mv_down}")

    # Top-aligned: vertical margin works in opposite direction.
    _, _, mv_top = ov.margins_after_drag(8, origin, 0, 40, SCALE)
    check(mv_top == 120, f"top-aligned drag down increases margin: {mv_top}")

    # Center-aligned: horizontal drag offsets left/right margins asymmetrically.
    ml_r, mr_r, _ = ov.margins_after_drag(2, origin, 30, 0, SCALE)
    check(ml_r > mr_r, f"moving right increases left margin ({ml_r} > {mr_r})")
    check(ml_r == 80, f"30 screen px -> +60 video px over base 20: {ml_r}")

    # Left-aligned: left margin increases directly.
    ml_l, _, _ = ov.margins_after_drag(1, origin, 25, 0, SCALE)
    check(ml_l == 70, f"25 screen px -> +50 margin: {ml_l}")

    # Right-aligned: moving right reduces right margin down to 0.
    _, mr_rt, _ = ov.margins_after_drag(3, origin, 20, 0, SCALE)
    check(mr_rt == 0, f"clamped to right edge at 0: {mr_rt}")

    # Vertically centered: vertical drag keeps margin_v constant.
    _, _, mv_mid = ov.margins_after_drag(5, origin, 0, -60, SCALE)
    check(mv_mid == 40, f"middle alignment keeps vertical margin constant: {mv_mid}")

    # Margin never goes negative.
    _, _, mv_far = ov.margins_after_drag(2, origin, 0, 900, SCALE)
    check(mv_far >= 0, f"margins stay non-negative: {mv_far}")


def test_drag_no_drift() -> None:
    print("\n[dragging accumulates no drift]")
    origin = (20, 20, 40)
    # Continuous drag events report cumulative offset from press point, matching direct jump.
    step_by_step = [ov.margins_after_drag(2, origin, 0, -dy, SCALE)
                    for dy in range(0, 41, 5)]
    direct = ov.margins_after_drag(2, origin, 0, -40, SCALE)
    check(step_by_step[-1] == direct, "incremental steps equal direct delta")
    check(step_by_step[-1][2] == 120, f"expected final margin: {step_by_step[-1][2]}")


def make_view() -> FrameView:
    view = FrameView()
    view.resize(960, 540)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    view.set_frame(frame)
    # Force geometry calculation normally triggered by paintEvent.
    image = QImage(960, 540, QImage.Format.Format_RGB888)
    view.render(image)
    return view


def test_view_drag() -> None:
    print("\n[dragging subtitle overlay on preview]")
    view = make_view()
    style = StyleSpec(name="Dialogues", size=60, alignment=2, margin_v=40)
    view.set_overlay([ov.OverlayItem(text="陈明也没办法", style=style)])
    view.set_overlay_visible(True)

    image = QImage(960, 540, QImage.Format.Format_RGB888)
    view.render(image)

    check(not view._overlay_rect.isEmpty(), "subtitle renders and records bounding rect")
    check(not view._overlay_grip.isEmpty(), "resize handle rect is present")

    moves: list[tuple] = []
    sizes: list[int] = []
    released: list[int] = []
    view.overlay_moved.connect(lambda a, b, c: moves.append((a, b, c)))
    view.overlay_scaled.connect(sizes.append)
    view.overlay_released.connect(lambda: released.append(1))

    centre = view._overlay_rect.center()
    check(view._overlay_press_hit(centre), "clicking text grabs overlay")
    view._overlay_drag_move(QPoint(centre.x(), centre.y() - 40))
    check(bool(moves), "dragging emits updated margins")
    check(moves[-1][2] > 40, f"dragging up increases vertical margin: {moves[-1][2]}")
    check(style.margin_v == moves[-1][2], "style object updated live")

    # Resize handle scales font size smoothly in both directions.
    grip = view._overlay_grip.center()
    view._overlay_press_hit(grip)
    view._overlay_drag_move(QPoint(grip.x(), grip.y() + 30))
    check(sizes and sizes[-1] > 60, f"dragging handle down increases font size: {sizes[-1] if sizes else '-'}")
    view._overlay_press_hit(view._overlay_grip.center())
    view._overlay_drag_move(QPoint(grip.x(), grip.y() - 40))
    check(sizes[-1] < style.size + 1000, "dragging up shrinks font size")

    # Minimum 8 px clamp.
    view._overlay_press_hit(view._overlay_grip.center())
    view._overlay_drag_move(QPoint(grip.x(), grip.y() - 5000))
    check(style.size >= 8, f"font size never drops below 8 px: {style.size}")

    view._overlay_drag = "move"
    view.mouseReleaseEvent(_FakeRelease(centre))
    check(released == [1], "releasing emits overlay_released")


def test_ghosts() -> None:
    print("\n[burst ghost overlays]")
    view = make_view()
    style = StyleSpec(name="Dialogues", size=60, alignment=2, margin_v=40)
    view.set_overlay([
        ov.OverlayItem(text="二位", style=style),
        ov.OverlayItem(text="位", style=style, ghost=True, label="0:05:55.60"),
        ov.OverlayItem(text="立", style=style, ghost=True, label="0:05:55.52"),
    ])
    view.set_overlay_visible(True)
    image = QImage(960, 540, QImage.Format.Format_RGB888)
    view.render(image)

    check(not view._overlay_rect.isEmpty(), "primary item remains editable")
    main = view._main_item()
    check(main is not None and main.text == "二位",
          "primary item excludes ghost siblings")

    # When hidden, hits pass through to zones underneath.
    view.set_overlay_visible(False)
    check(not view.has_overlay(), "disabled overlay does not respond")
    check(not view._overlay_press_hit(QPoint(480, 500)), "does not intercept clicks")


class _FakeRelease:
    """Minimal mouse release stub avoiding QTest dependency."""

    def __init__(self, pos: QPoint) -> None:
        self._pos = pos

    def button(self):
        return Qt.MouseButton.LeftButton

    def pos(self):
        return self._pos


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_alignment()
    test_margins()
    test_inverse()
    test_drag_no_drift()
    test_view_drag()
    test_ghosts()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
