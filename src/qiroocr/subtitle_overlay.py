"""Draw an approximate ASS subtitle overlay on a video frame.

The preview supports scaled font size, numpad alignment, ASS margins, outline
and shadow to help judge placement and compare nearby lines. It does not render
override tags, karaoke, or fonts that are not installed. Video-pixel dimensions
are multiplied by ``scale`` for the preview.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from qiroocr.models import StyleSpec

# Screen-pixel gap between the main line and each ghost.
GHOST_GAP = 4


@dataclass
class OverlayItem:
    """A line to draw over the frame."""

    text: str
    style: StyleSpec
    ghost: bool = False
    label: str = ""          # e.g. time for burst siblings
    sub_id: int = 0          # id() of the ExtractedSub, for hit testing
    # All simultaneous zones are drawn, but only the primary item has an
    # editing frame and resize handle.
    primary: bool = False


def alignment_parts(alignment: int) -> tuple[Qt.AlignmentFlag, str]:
    """Map numpad alignment 1-9 to horizontal alignment and vertical anchor."""
    a = alignment if 1 <= alignment <= 9 else 2
    horizontal = {
        1: Qt.AlignmentFlag.AlignLeft,
        2: Qt.AlignmentFlag.AlignHCenter,
        3: Qt.AlignmentFlag.AlignRight,
    }[(a - 1) % 3 + 1]
    vertical = "bottom" if a <= 3 else ("middle" if a <= 6 else "top")
    return horizontal, vertical


def layout_rect(
    style: StyleSpec,
    draw_rect: QRect,
    scale: float,
    text_w: float,
    text_h: float,
    offset: float = 0.0,
) -> QRectF:
    """Return the text block's position within the drawn frame.

    ``offset`` shifts blocks outward to stack ghosts without overlap.
    """
    horizontal, vertical = alignment_parts(style.alignment)
    ml = style.margin_l * scale
    mr = style.margin_r * scale
    mv = style.margin_v * scale

    left = draw_rect.left() + ml
    right = draw_rect.right() - mr
    usable = max(1.0, right - left)

    if horizontal == Qt.AlignmentFlag.AlignLeft:
        x = left
    elif horizontal == Qt.AlignmentFlag.AlignRight:
        x = right - text_w
    else:
        x = left + (usable - text_w) / 2

    if vertical == "bottom":
        y = draw_rect.bottom() - mv - text_h - offset
    elif vertical == "top":
        y = draw_rect.top() + mv + offset
    else:
        y = draw_rect.top() + (draw_rect.height() - text_h) / 2 + offset

    return QRectF(x, y, text_w, text_h)


@lru_cache(maxsize=64)
def _font_cached(family: str, px: int, bold: bool, italic: bool) -> QFont:
    font = QFont(family or "Arial")
    font.setPixelSize(max(6, px))
    font.setBold(bold)
    font.setItalic(italic)
    return font


@lru_cache(maxsize=64)
def _color_cached(value: str) -> QColor:
    return QColor(value)


def font_for(style: StyleSpec, scale: float) -> QFont:
    return _font_cached(
        style.font or "Arial",
        max(6, int(round(style.size * scale))),
        bool(style.bold),
        bool(style.italic),
    )


def measure(painter: QPainter, item: OverlayItem, scale: float) -> tuple[float, float, list[str]]:
    """Return the scaled text block's width, height, and lines."""
    painter.setFont(font_for(item.style, scale))
    metrics = QFontMetricsF(painter.font())
    lines = (item.text or "").replace("\\N", "\n").split("\n") or [""]
    width = max((metrics.horizontalAdvance(line) for line in lines), default=0.0)
    height = metrics.height() * len(lines)
    return width, height, lines


def draw_subtitle(
    painter: QPainter,
    item: OverlayItem,
    draw_rect: QRect,
    scale: float,
    offset: float = 0.0,
) -> QRect:
    """Draw a line and return its rectangle for dragging."""
    if not (item.text or "").strip():
        return QRect()

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    width, height, lines = measure(painter, item, scale)
    box = layout_rect(item.style, draw_rect, scale, width, height, offset)
    metrics = QFontMetricsF(painter.font())

    style = item.style
    fill = _color_cached(style.primary)
    outline = _color_cached(style.outline_color)
    if item.ghost:
        # Keep ghosts visible without competing with the main line.
        fill = QColor(214, 214, 220, 130)
        outline = QColor(0, 0, 0, 130)

    outline_w = max(0.0, style.outline * scale)
    shadow_d = max(0.0, style.shadow * scale)

    for i, line in enumerate(lines):
        if not line:
            continue
        line_w = metrics.horizontalAdvance(line)
        horizontal, _ = alignment_parts(style.alignment)
        if horizontal == Qt.AlignmentFlag.AlignLeft:
            lx = box.left()
        elif horizontal == Qt.AlignmentFlag.AlignRight:
            lx = box.right() - line_w
        else:
            lx = box.left() + (box.width() - line_w) / 2
        baseline = box.top() + metrics.ascent() + i * metrics.height()

        path = QPainterPath()
        path.addText(QPointF(lx, baseline), painter.font(), line)

        if shadow_d and not item.ghost:
            shadow = QColor(0, 0, 0, 160)
            painter.translate(shadow_d, shadow_d)
            painter.fillPath(path, shadow)
            painter.translate(-shadow_d, -shadow_d)

        if outline_w:
            pen = QPen(outline, outline_w * 2)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(path, pen)

        painter.fillPath(path, fill)

    if item.ghost and item.label:
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor(160, 160, 168, 210))
        painter.drawText(
            QRectF(box.left() - 96, box.top(), 90, box.height()),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            item.label,
        )

    painter.restore()
    return box.toRect()


def margins_after_drag(
    alignment: int,
    origin: tuple[int, int, int],
    dx: float,
    dy: float,
    scale: float,
) -> tuple[int, int, int]:
    """Return left, right, and vertical margins after a screen-pixel drag.

    Use the margins at the start of the drag rather than the absolute block
    position to avoid accumulated drift and rounding errors at reduced scale.
    """
    scale = scale or 1.0
    horizontal, vertical = alignment_parts(alignment)
    ml0, mr0, mv0 = origin
    vx, vy = dx / scale, dy / scale

    if horizontal == Qt.AlignmentFlag.AlignLeft:
        margin_l, margin_r = ml0 + vx, mr0
    elif horizontal == Qt.AlignmentFlag.AlignRight:
        margin_l, margin_r = ml0, mr0 - vx
    else:
        # ASS shifts centered text by unbalancing the side margins.
        base = (ml0 + mr0) / 2
        margin_l, margin_r = base + vx, base - vx

    if vertical == "bottom":
        margin_v = mv0 - vy       # moving up increases the bottom margin
    elif vertical == "top":
        margin_v = mv0 + vy
    else:
        margin_v = mv0            # vertical margin does not move centered text

    clamp = lambda v: int(max(0, min(round(v), 10000)))  # noqa: E731
    return clamp(margin_l), clamp(margin_r), clamp(margin_v)
