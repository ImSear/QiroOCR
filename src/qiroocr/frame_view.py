"""Frame preview with editable zones and a subtitle overlay.

Converts between widget and video pixels so zone geometry stays independent of
window size. Displays N zones simultaneously, supports 8 resize handles, body
dragging, keyboard nudging, and drag-to-create mode. Also renders the optional
ASS subtitle preview overlay directly on top of the video frame.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from qiroocr.i18n import tr
from qiroocr.models import Zone
from qiroocr.subtitle_overlay import (
    GHOST_GAP,
    OverlayItem,
    draw_subtitle,
    margins_after_drag,
)

_HANDLE = 9          # Handle size in screen pixels.
_GRAB = 11           # Grab tolerance in screen pixels.
_MIN_SIZE = 8        # Minimum zone size in video pixels.
_MIN_FONT = 8        # Minimum font size during handle drag.

# Handles in order: corners and edge centers.
_TL, _T, _TR, _R, _BR, _B, _BL, _L = range(8)
_CURSORS = {
    _TL: Qt.CursorShape.SizeFDiagCursor,
    _BR: Qt.CursorShape.SizeFDiagCursor,
    _TR: Qt.CursorShape.SizeBDiagCursor,
    _BL: Qt.CursorShape.SizeBDiagCursor,
    _T: Qt.CursorShape.SizeVerCursor,
    _B: Qt.CursorShape.SizeVerCursor,
    _L: Qt.CursorShape.SizeHorCursor,
    _R: Qt.CursorShape.SizeHorCursor,
}


def _event_pos(ev) -> QPoint:
    if hasattr(ev, "position"):
        return ev.position().toPoint()
    return ev.pos()


class FrameView(QWidget):
    zone_created = Signal(int, int, int, int)   # x, y, width, and height in video pixels.
    zone_changed = Signal(str)                  # Zone ID during drag.
    zone_edited = Signal(str)                   # Zone ID on release, for persistence.
    zone_selected = Signal(str)                 # Zone ID; empty means none.
    zone_delete_requested = Signal(str)
    add_mode_finished = Signal()
    # Subtitle overlay: (margin_l, margin_r, margin_v) and font size.
    overlay_moved = Signal(int, int, int)
    overlay_scaled = Signal(int)
    overlay_released = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bgr_buf: np.ndarray | None = None
        self._qimg: QImage | None = None
        self._frame_seq = 0
        self._scaled_pixmap: QPixmap | None = None
        self._scaled_key: tuple[int, int, int, bool] | None = None
        self._fast_preview = False
        self._video_w = 0
        self._video_h = 0
        self._zones: list[Zone] = []
        self._selected: str = ""

        self._draw_rect = QRect()
        self._scale = 1.0

        self._add_mode = False
        self._drag: str = ""              # "" | "create" | "move" | "resize"
        self._drag_zone: Zone | None = None
        self._handle = -1
        self._press = QPoint()
        self._orig: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._new_rect = QRect()          # Rectangle being created.

        # Subtitle overlay drawn over the frame.
        self._overlay: list[OverlayItem] = []
        self._overlay_on = False
        self._overlay_rect = QRect()      # Main line position.
        self._overlay_grip = QRect()      # Size handle.
        self._overlay_drag = ""           # "" | "move" | "size"
        self._overlay_press = QPoint()
        self._overlay_orig = QRect()
        self._overlay_orig_size = 0
        self._overlay_orig_margins: tuple[int, int, int] = (0, 0, 0)

        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setStyleSheet("background: #05070d;")

    # ── Public API ───────────────────────────────────────────────────────────
    def set_frame(
        self, bgr: np.ndarray, video_size: tuple[int, int] | None = None
    ) -> None:
        """Store an OpenCV BGR frame independently of caller buffer mutations."""
        buf = np.array(bgr, copy=True, order="C")
        h, w = buf.shape[:2]
        if video_size is not None and video_size[0] > 0 and video_size[1] > 0:
            self._video_w, self._video_h = int(video_size[0]), int(video_size[1])
        else:
            self._video_w, self._video_h = w, h
        # Keep buf alive on self so zero-copy QImage data remains valid.
        self._bgr_buf = buf
        self._qimg = QImage(buf.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        self._frame_seq += 1
        self._scaled_pixmap = None
        self._scaled_key = None
        self.update()

    def set_fast_preview(self, fast: bool) -> None:
        """Use fast nearest scaling during dragging or playback."""
        fast = bool(fast)
        if fast != self._fast_preview:
            self._fast_preview = fast
            if not fast:
                self._scaled_pixmap = None
                self._scaled_key = None
                self.update()

    def clear_frame(self) -> None:
        self._bgr_buf = None
        self._qimg = None
        self._frame_seq += 1
        self._scaled_pixmap = None
        self._scaled_key = None
        self._video_w = self._video_h = 0
        self.update()

    def has_frame(self) -> bool:
        return self._qimg is not None

    def video_size(self) -> tuple[int, int]:
        return self._video_w, self._video_h

    def set_zones(self, zones: list[Zone]) -> None:
        self._zones = zones
        if not any(z.id == self._selected for z in zones):
            self._selected = ""
        self.update()

    def set_selected(self, zone_id: str) -> None:
        if zone_id != self._selected:
            self._selected = zone_id or ""
            self.update()

    def selected_id(self) -> str:
        return self._selected

    def begin_add(self) -> bool:
        """Enable drag-to-create zone mode."""
        if self._qimg is None:
            return False
        self._add_mode = True
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()
        return True

    def cancel_add(self) -> None:
        if self._add_mode:
            self._add_mode = False
            self._drag = ""
            self._new_rect = QRect()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.add_mode_finished.emit()
            self.update()

    def is_adding(self) -> bool:
        return self._add_mode

    # ── Subtitle overlay ─────────────────────────────────────────────────────
    def set_overlay(self, items: list[OverlayItem]) -> None:
        """Lines to draw over the frame; the first non-ghost line is editable."""
        self._overlay = list(items or [])
        self.update()

    def set_overlay_visible(self, visible: bool) -> None:
        self._overlay_on = bool(visible)
        if not visible:
            self._overlay_drag = ""
        self.update()

    def overlay_visible(self) -> bool:
        return self._overlay_on

    def has_overlay(self) -> bool:
        return self._overlay_on and any(not i.ghost for i in self._overlay)

    def _main_item(self) -> OverlayItem | None:
        real = [i for i in self._overlay if not i.ghost]
        return next((i for i in real if i.primary), real[0] if real else None)

    # ── Geometry ─────────────────────────────────────────────────────────────
    def _recompute(self) -> None:
        if self._qimg is None or not self._video_w or not self._video_h:
            self._draw_rect = QRect()
            self._scale = 1.0
            return
        ww, wh = self.width(), self.height()
        scale = min(ww / self._video_w, wh / self._video_h)
        dw, dh = int(self._video_w * scale), int(self._video_h * scale)
        self._scale = scale if scale > 0 else 1.0
        self._draw_rect = QRect((ww - dw) // 2, (wh - dh) // 2, dw, dh)

    def _to_video(self, point: QPoint) -> tuple[float, float]:
        s = self._scale or 1.0
        return (
            (point.x() - self._draw_rect.x()) / s,
            (point.y() - self._draw_rect.y()) / s,
        )

    def _rect_to_widget(self, x: int, y: int, w: int, h: int) -> QRect:
        s = self._scale or 1.0
        return QRect(
            int(self._draw_rect.x() + x * s),
            int(self._draw_rect.y() + y * s),
            max(1, int(w * s)),
            max(1, int(h * s)),
        )

    def _zone_rect(self, zone: Zone) -> QRect:
        return self._rect_to_widget(zone.x, zone.y, zone.w, zone.h)

    def _handle_rects(self, r: QRect) -> list[QRect]:
        cx, cy = r.center().x(), r.center().y()
        pts = [
            (r.left(), r.top()),
            (cx, r.top()),
            (r.right(), r.top()),
            (r.right(), cy),
            (r.right(), r.bottom()),
            (cx, r.bottom()),
            (r.left(), r.bottom()),
            (r.left(), cy),
        ]
        return [
            QRect(px - _HANDLE // 2, py - _HANDLE // 2, _HANDLE, _HANDLE)
            for px, py in pts
        ]

    def _hit(self, pos: QPoint) -> tuple[Zone | None, int]:
        """Return the zone and handle under the cursor, prioritizing the selected zone."""
        ordered = sorted(self._zones, key=lambda z: z.id != self._selected)
        for zone in ordered:
            if not zone.is_valid():
                continue
            r = self._zone_rect(zone)
            if zone.id == self._selected:
                for i, hr in enumerate(self._handle_rects(r)):
                    if hr.adjusted(-2, -2, 2, 2).contains(pos):
                        return zone, i
            if r.adjusted(-_GRAB // 2, -_GRAB // 2, _GRAB // 2, _GRAB // 2).contains(pos):
                return zone, -1
        return None, -1

    def _clamp(self, x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
        w = max(_MIN_SIZE, min(w, self._video_w))
        h = max(_MIN_SIZE, min(h, self._video_h))
        x = max(0, min(x, self._video_w - w))
        y = max(0, min(y, self._video_h - h))
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    # ── Painting ─────────────────────────────────────────────────────────────
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        self._paint_contents(p)
        p.end()

    def _paint_contents(self, p: QPainter) -> None:
        p.fillRect(self.rect(), QColor(10, 10, 11))
        self._recompute()

        if self._qimg is None:
            self._paint_empty(p)
            return

        target_sz = self._draw_rect.size()
        if target_sz.width() > 0 and target_sz.height() > 0:
            cache_key = (
                self._frame_seq,
                target_sz.width(),
                target_sz.height(),
                self._fast_preview,
            )
            if self._scaled_pixmap is None or self._scaled_key != cache_key:
                mode = (
                    Qt.TransformationMode.FastTransformation
                    if self._fast_preview
                    else Qt.TransformationMode.SmoothTransformation
                )
                scaled = self._qimg.scaled(
                    target_sz, Qt.AspectRatioMode.IgnoreAspectRatio, mode
                )
                self._scaled_pixmap = QPixmap.fromImage(scaled)
                self._scaled_key = cache_key
            p.drawPixmap(self._draw_rect, self._scaled_pixmap)
        else:
            p.drawImage(self._draw_rect, self._qimg)

        for zone in self._zones:
            if zone.is_valid():
                self._paint_zone(p, zone)

        if self._overlay_on:
            self._paint_overlay(p)

        if self._drag == "create" and not self._new_rect.isEmpty():
            p.setPen(QPen(QColor(56, 239, 125), 2, Qt.PenStyle.DashLine))
            p.drawRect(self._new_rect.normalized())

        if self._add_mode and self._drag != "create":
            self._paint_banner(
                p, tr("Drag over the frame to create a zone  ·  Esc to cancel")
            )

    def _paint_overlay(self, p: QPainter) -> None:
        """Draw the selected subtitle and its burst siblings stacked above it."""
        self._overlay_rect = QRect()
        self._overlay_grip = QRect()
        if not self._overlay or self._draw_rect.isEmpty():
            return

        # Draw each real line at its styled position, including simultaneous dialogue and lyrics.
        main = self._main_item()
        if main is None:
            return
        for item in self._overlay:
            if item.ghost or item is main:
                continue
            draw_subtitle(p, item, self._draw_rect, self._scale, 0.0)

        rect = draw_subtitle(p, main, self._draw_rect, self._scale, 0.0)
        if rect.isEmpty():
            return
        self._overlay_rect = rect

        # Stack ghosts above the line so burst readings can be compared at a glance.
        offset = rect.height() + GHOST_GAP * 2
        for item in self._overlay:
            if not item.ghost:
                continue
            ghost_rect = draw_subtitle(p, item, self._draw_rect, self._scale, offset)
            if not ghost_rect.isEmpty():
                offset += ghost_rect.height() + GHOST_GAP

        # Draw the editing frame and bottom-right size handle.
        frame = rect.adjusted(-6, -4, 6, 4)
        p.setPen(QPen(QColor(56, 239, 125, 150), 1, Qt.PenStyle.DashLine))
        p.drawRect(frame)

        grip = QRect(frame.right() - _HANDLE, frame.bottom() - _HANDLE, _HANDLE, _HANDLE)
        self._overlay_grip = grip
        p.setPen(QPen(QColor(24, 24, 26), 1))
        p.setBrush(QColor(56, 239, 125))
        p.drawRect(grip)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Place the label below the frame to avoid obscuring ghosts.
        tag = f"{main.style.ass_name()}  ·  {main.style.size} px"
        p.setFont(QFont("Segoe UI", 8))
        tw = p.fontMetrics().horizontalAdvance(tag) + 12
        below = frame.bottom() + 3
        ty = below if below + 16 <= self._draw_rect.bottom() else frame.top() - 18
        bg = QRect(frame.left(), ty, tw, 16)
        p.fillRect(bg, QColor(0, 0, 0, 190))
        p.setPen(QColor(56, 239, 125))
        p.drawText(bg.adjusted(6, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, tag)

    def _paint_empty(self, p: QPainter) -> None:
        p.setPen(QColor(120, 120, 128))
        f = QFont("Segoe UI", 11)
        p.setFont(f)
        p.drawText(
            self.rect(), Qt.AlignmentFlag.AlignCenter, tr("Open a video to get started")
        )

    def _paint_banner(self, p: QPainter, text: str) -> None:
        p.fillRect(QRect(0, 0, self.width(), 28), QColor(0, 0, 0, 170))
        p.setPen(QColor(236, 236, 238))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(12, 19, text)

    def _paint_zone(self, p: QPainter, zone: Zone) -> None:
        color = QColor(zone.color)
        r = self._zone_rect(zone)
        selected = zone.id == self._selected

        if not zone.enabled:
            color.setAlpha(110)

        if selected:
            fill = QColor(color)
            fill.setAlpha(38)
            p.fillRect(r, fill)

        pen = QPen(color, 2 if selected else 1)
        if not zone.enabled:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawRect(r)

        # Place the name and dimensions above the rectangle, or inside if needed.
        label = f"{zone.name}  ·  {zone.w}×{zone.h} @ ({zone.x},{zone.y})"
        p.setFont(
            QFont("Segoe UI", 8, QFont.Weight.Bold if selected else QFont.Weight.Normal)
        )
        tw = p.fontMetrics().horizontalAdvance(label) + 12
        ty = r.top() - 19 if r.top() >= 22 else r.top() + 2
        bg = QRect(r.left(), ty, tw, 17)
        p.fillRect(bg, QColor(0, 0, 0, 185))
        p.setPen(color)
        p.drawText(bg.adjusted(6, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, label)

        if selected:
            p.setPen(QPen(QColor(24, 24, 26), 1))
            p.setBrush(color)
            for hr in self._handle_rects(r):
                p.drawRect(hr)
            p.setBrush(Qt.BrushStyle.NoBrush)

    # ── Mouse ────────────────────────────────────────────────────────────────
    def mousePressEvent(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton or self._qimg is None:
            return
        pos = _event_pos(ev)
        self._press = pos

        if self._add_mode:
            self._drag = "create"
            self._new_rect = QRect(pos, pos)
            self.update()
            return

        # The visible subtitle overlay takes precedence inside its rectangle.
        if self._overlay_press_hit(pos):
            return

        zone, handle = self._hit(pos)
        if zone is None:
            if self._selected:
                self._selected = ""
                self.zone_selected.emit("")
                self.update()
            return

        if zone.id != self._selected:
            self._selected = zone.id
            self.zone_selected.emit(zone.id)
            # Reevaluate after selection reveals its handles.
            zone, handle = self._hit(pos)
            if zone is None:
                self.update()
                return

        self._drag_zone = zone
        self._handle = handle
        self._orig = zone.rect()
        self._drag = "resize" if handle >= 0 else "move"
        self.update()

    def _overlay_press_hit(self, pos: QPoint) -> bool:
        """Start dragging if the click hits the subtitle overlay."""
        if not self.has_overlay():
            return False
        main = self._main_item()
        if main is None:
            return False

        if not self._overlay_grip.isEmpty() and self._overlay_grip.adjusted(
            -3, -3, 3, 3
        ).contains(pos):
            self._overlay_drag = "size"
        elif not self._overlay_rect.isEmpty() and self._overlay_rect.adjusted(
            -6, -4, 6, 4
        ).contains(pos):
            self._overlay_drag = "move"
        else:
            return False

        self._overlay_press = pos
        self._overlay_orig = QRect(self._overlay_rect)
        self._overlay_orig_size = main.style.size
        self._overlay_orig_margins = (
            main.style.margin_l,
            main.style.margin_r,
            main.style.margin_v,
        )
        return True

    def _overlay_drag_move(self, pos: QPoint) -> None:
        main = self._main_item()
        if main is None:
            return

        if self._overlay_drag == "size":
            # Resize the font with a lower bound to keep the text visible.
            delta = (pos.y() - self._overlay_press.y()) / (self._scale or 1.0)
            size = int(round(self._overlay_orig_size + delta))
            size = max(_MIN_FONT, min(size, 500))
            if size != main.style.size:
                main.style.size = size
                self.overlay_scaled.emit(size)
            self.update()
            return

        margins = margins_after_drag(
            main.style.alignment,
            self._overlay_orig_margins,
            pos.x() - self._overlay_press.x(),
            pos.y() - self._overlay_press.y(),
            self._scale,
        )
        main.style.margin_l, main.style.margin_r, main.style.margin_v = margins
        self.overlay_moved.emit(*margins)
        self.update()

    def mouseMoveEvent(self, ev) -> None:
        pos = _event_pos(ev)

        if self._overlay_drag:
            self._overlay_drag_move(pos)
            return

        if not self._drag:
            self._update_cursor(pos)
            return

        if self._drag == "create":
            self._new_rect = QRect(self._press, pos).normalized()
            self.update()
            return

        zone = self._drag_zone
        if zone is None:
            return
        s = self._scale or 1.0
        dx = (pos.x() - self._press.x()) / s
        dy = (pos.y() - self._press.y()) / s
        ox, oy, ow, oh = self._orig

        if self._drag == "move":
            zone.x, zone.y, zone.w, zone.h = self._clamp(ox + dx, oy + dy, ow, oh)
        else:
            zone.x, zone.y, zone.w, zone.h = self._resized(ox, oy, ow, oh, dx, dy)

        self.zone_changed.emit(zone.id)
        self.update()

    def _resized(self, ox, oy, ow, oh, dx, dy) -> tuple[int, int, int, int]:
        left, top, right, bottom = ox, oy, ox + ow, oy + oh
        h = self._handle
        if h in (_TL, _L, _BL):
            left += dx
        if h in (_TR, _R, _BR):
            right += dx
        if h in (_TL, _T, _TR):
            top += dy
        if h in (_BL, _B, _BR):
            bottom += dy
        # Normalize crossed edges instead of inverting the rectangle.
        x0, x1 = min(left, right), max(left, right)
        y0, y1 = min(top, bottom), max(top, bottom)
        return self._clamp(x0, y0, x1 - x0, y1 - y0)

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pos = _event_pos(ev)

        if self._overlay_drag:
            self._overlay_drag = ""
            self.overlay_released.emit()
            self._update_cursor(pos)
            return

        if self._drag == "create":
            rect = QRect(self._press, pos).normalized()
            self._drag = ""
            self._new_rect = QRect()
            self._add_mode = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.add_mode_finished.emit()
            if rect.width() > 4 and rect.height() > 4:
                x0, y0 = self._to_video(rect.topLeft())
                x1, y1 = self._to_video(rect.bottomRight())
                x, y, w, h = self._clamp(
                    min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)
                )
                if w >= _MIN_SIZE and h >= _MIN_SIZE:
                    self.zone_created.emit(x, y, w, h)
            self.update()
            return

        if self._drag in ("move", "resize") and self._drag_zone is not None:
            self.zone_edited.emit(self._drag_zone.id)

        self._drag = ""
        self._drag_zone = None
        self._handle = -1
        self._update_cursor(pos)

    def _update_cursor(self, pos: QPoint) -> None:
        if self._add_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return

        if self.has_overlay():
            if not self._overlay_grip.isEmpty() and self._overlay_grip.adjusted(
                -3, -3, 3, 3
            ).contains(pos):
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                return
            if not self._overlay_rect.isEmpty() and self._overlay_rect.adjusted(
                -6, -4, 6, 4
            ).contains(pos):
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                return

        zone, handle = self._hit(pos)
        if zone is None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif handle >= 0:
            self.setCursor(_CURSORS[handle])
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def leaveEvent(self, _ev) -> None:
        if not self._drag and not self._add_mode:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    # ── Keyboard ─────────────────────────────────────────────────────────────
    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape and self._add_mode:
            self.cancel_add()
            return

        zone = next((z for z in self._zones if z.id == self._selected), None)
        if zone is None:
            super().keyPressEvent(ev)
            return

        if ev.key() == Qt.Key.Key_Delete:
            self.zone_delete_requested.emit(zone.id)
            return

        step = 10 if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1
        dx = dy = 0
        if ev.key() == Qt.Key.Key_Left:
            dx = -step
        elif ev.key() == Qt.Key.Key_Right:
            dx = step
        elif ev.key() == Qt.Key.Key_Up:
            dy = -step
        elif ev.key() == Qt.Key.Key_Down:
            dy = step
        else:
            super().keyPressEvent(ev)
            return

        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            # Ctrl plus arrows resizes instead of moving.
            zone.x, zone.y, zone.w, zone.h = self._clamp(
                zone.x, zone.y, zone.w + dx, zone.h + dy
            )
        else:
            zone.x, zone.y, zone.w, zone.h = self._clamp(
                zone.x + dx, zone.y + dy, zone.w, zone.h
            )
        self.zone_changed.emit(zone.id)
        self.zone_edited.emit(zone.id)
        self.update()
