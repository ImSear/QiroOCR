"""Aegisub-style subtitle editor for reviewing extraction results.

Opened when OCR completes: video preview above, grid and line inspector below.
Operates directly on the session's ``ExtractedSub`` objects (inclusive frames,
``edited``, ``original``, and timestamps via ``timeline.apply`` or FPS). The host
simply instantiates the widget, calls ``load``, and connects ``changed`` / ``closed``.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path

import numpy as np

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QRect, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
    QUndoCommand,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import tr, trf
from qiroocr.models import ExtractedSub, StyleSpec
from qiroocr.session import display_flag, normalize_legacy
from qiroocr.subtitle_overlay import OverlayItem, draw_subtitle
from qiroocr.theme import C, STYLESHEET

# OpenCV: CAP_PROP_POS_FRAMES = 1, FRAME_COUNT = 7, FPS = 5.
_POS_FRAMES = 1
_FRAME_COUNT = 7

_COLS = ["#", "Start", "End", "Duration", "CPS", "Text", "Conf.", "Source"]
_COL_START, _COL_END, _COL_DUR, _COL_CPS, _COL_TEXT, _COL_CONF, _COL_SRC = 1, 2, 3, 4, 5, 6, 7
_TEXT_MIN = 180
_CACHE = 24

_SOURCE = {
    "paddle": "PaddleOCR",
    "lens": "Lens",
    "manual": "Manual",
    "onejev": "OneJev",
    "gemini": "Gemini",
}

_HELP = (
    "Space                Play / pause\n"
    "Ctrl+P               Play the line\n"
    "←  →                 Previous / next frame\n"
    "↑  ↓                 Previous / next line\n"
    "Ctrl+←  Ctrl+→       Previous / next line\n"
    "[  or  Ctrl+3        Start at the current frame\n"
    "]  or  Ctrl+4        End at the current frame\n"
    "Alt+←  Alt+→         Move the start ±1 frame\n"
    "Alt+Shift+← / →      Move the end ±1 frame\n"
    "Ctrl+D               Split at the cursor\n"
    "Ctrl+M               Join the selected lines\n"
    "Ctrl+Shift+D         Duplicate\n"
    "Insert               Insert a line at this frame\n"
    "Del                  Delete / restore\n"
    "Ctrl+Shift+S         Snap the end to the next line\n"
    "Ctrl+I               Shift lines…\n"
    "Ctrl+Z  Ctrl+Y       Undo / redo\n"
    "Click a row          Go to the line start\n"
    "Double click         Go to the start (or the end in that column)"
)


# ── Times ────────────────────────────────────────────────────────────────────
def format_ass(seconds: float) -> str:
    """Format ``H:MM:SS.cc`` at ASS centisecond precision."""
    total_cs = max(0, int(round(float(seconds) * 100)))
    h, rem = divmod(total_cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_ass(text: str) -> float:
    """Parse ``H:MM:SS.cc``, ``MM:SS.cc``, or seconds into seconds."""
    raw = (text or "").strip().replace(",", ".")
    if not raw:
        return 0.0
    parts = raw.split(":")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return 0.0
    if len(values) == 3:
        return values[0] * 3600 + values[1] * 60 + values[2]
    if len(values) == 2:
        return values[0] * 60 + values[1]
    return values[0]


def _cps(sub: ExtractedSub, fps: float) -> float:
    chars = sum(1 for c in (sub.text or "") if not c.isspace())
    dur = max(0.0, sub.end_seconds(fps) - sub.start_seconds(fps))
    return chars / dur if dur > 0 else 0.0


def _display_text(sub: ExtractedSub) -> str:
    text = sub.text or ""
    if getattr(sub, "writing_mode", "") == "vertical":
        return "\n".join(c for c in text if not c.isspace())
    return text.replace("\\N", "\n")


def _state(sub: ExtractedSub) -> dict:
    data = sub.snapshot()
    data["deleted"] = sub.deleted
    data["removed_by"] = sub.removed_by
    data["validation_status"] = sub.validation_status
    data["paddle_text"] = sub.paddle_text
    return data


def _restore(sub: ExtractedSub, data: dict) -> None:
    data = normalize_legacy(data)
    sub.apply_snapshot(data)
    sub.deleted = bool(data.get("deleted", False))
    sub.removed_by = str(data.get("removed_by", ""))
    if "validation_status" in data:
        sub.validation_status = data["validation_status"]
    if "paddle_text" in data:
        sub.paddle_text = data["paddle_text"]


def _ensure_original(sub: ExtractedSub) -> None:
    if not sub.original:
        sub.original = sub.snapshot()


def _severe_flag(sub) -> bool:
    """Identify problem warnings; pending visual or boundary reviews use amber, not red."""
    flag = normalize_legacy({"flagged": getattr(sub, "flagged", "") or ""})["flagged"]
    mild = (
        "visual validation pending",
        "timing boundaries need review",
        "timing boundaries to review",
    )
    parts = [p.strip() for p in flag.split(";") if p.strip()]
    return any(p not in mild for p in parts)


def _flag_tooltip(sub) -> str:
    return display_flag(sub.flagged)


def _row_color(sub: ExtractedSub) -> str:
    if sub.deleted:
        return C["panel"]
    if _severe_flag(sub) or getattr(sub, "validation_status", "") == "failed":
        return C["row_bad"]
    if sub.source == "manual" or sub.edited:
        return C["row_warn"]
    if sub.flagged or getattr(sub, "validation_status", "") == "review":
        return C["row_warn"]
    if sub.confidence < 0.70:
        return C["row_bad"]
    if sub.confidence < 0.85:
        return C["row_warn"]
    return C["row_ok"]


# ── Video view ───────────────────────────────────────────────────────────────
class _Preview(QWidget):
    """Display an aspect-preserving scaled frame with the current line overlaid."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bgr_buf: np.ndarray | None = None
        self._qimg: QImage | None = None
        self._frame_seq = 0
        self._scaled_pm: QPixmap | None = None
        self._scaled_key: tuple[int, int, int] | None = None
        self._video_w = 0
        self._video_h = 0
        self._text = ""
        self._style = StyleSpec(font="Arial", size=48, alignment=2, outline=3.0, shadow=1.0)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setStyleSheet(f"background: {C['canvas']};")

    def set_frame(self, bgr: np.ndarray | None) -> None:
        if bgr is None or getattr(bgr, "size", 0) == 0:
            self.clear()
            return
        buf = np.array(bgr, copy=True, order="C")
        h, w = buf.shape[:2]
        self._video_w, self._video_h = w, h
        self._bgr_buf = buf
        self._qimg = QImage(buf.data, w, h, 3 * w, QImage.Format.Format_BGR888)
        self._frame_seq += 1
        self._scaled_pm = None
        self._scaled_key = None
        self.update()

    def set_subtitle(self, text: str) -> None:
        if text != self._text:
            self._text = text or ""
            self.update()

    def clear(self) -> None:
        self._bgr_buf = None
        self._qimg = None
        self._frame_seq += 1
        self._scaled_pm = None
        self._scaled_key = None
        self._text = ""
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(C["canvas"]))
        if self._qimg is None:
            p.setPen(QColor(C["faint"]))
            p.setFont(QFont("Segoe UI", 11))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("No video"))
            p.end()
            return
        ww, wh = self.width(), self.height()
        scale = min(ww / self._video_w, wh / self._video_h) if self._video_w and self._video_h else 1.0
        dw, dh = max(1, int(self._video_w * scale)), max(1, int(self._video_h * scale))
        rect = QRect((ww - dw) // 2, (wh - dh) // 2, dw, dh)
        key = (self._frame_seq, dw, dh)
        if self._scaled_pm is None or self._scaled_key != key:
            pm = QPixmap.fromImage(self._qimg)
            self._scaled_pm = (
                pm.scaled(dw, dh, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
                if (dw != self._video_w or dh != self._video_h)
                else pm
            )
            self._scaled_key = key
        p.drawPixmap(rect.topLeft(), self._scaled_pm)
        if self._text.strip():
            item = OverlayItem(text=self._text, style=self._style, primary=True)
            draw_subtitle(p, item, rect, scale if scale > 0 else 1.0)
        p.end()


# ── Undo ─────────────────────────────────────────────────────────────────────
class _EditCommand(QUndoCommand):
    """Undo changes, additions, and removals in the ``ExtractedSub`` list."""

    def __init__(
        self,
        editor: "SubtitleEditor",
        title: str,
        mutations: list[tuple[ExtractedSub, dict, dict]] | None = None,
        added: list[ExtractedSub] | None = None,
        removed: list[ExtractedSub] | None = None,
        anchor: ExtractedSub | None = None,
        select: ExtractedSub | None = None,
        light: bool = False,
        merge_id: int = -1,
        merge_key: int = 0,
    ) -> None:
        super().__init__(title)
        self._ed = editor
        self._mutations = list(mutations or [])
        self._added = list(added or [])
        self._removed = list(removed or [])
        self._anchor = anchor
        self._select = select
        self._select_undo = editor.current_sub()
        self._light = light
        self._merge_id = merge_id
        self._merge_key = merge_key

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, _EditCommand):
            return False
        if self._merge_id < 0 or other._merge_id != self._merge_id:
            return False
        if other._merge_key != self._merge_key or not other._mutations:
            return False
        sub, before, _ = self._mutations[0]
        if other._mutations[0][0] is not sub:
            return False
        self._mutations = [(sub, before, other._mutations[0][2])]
        return True

    def redo(self) -> None:
        subs = self._ed._subs
        for sub in self._removed:
            if sub in subs:
                subs.remove(sub)
        if self._added:
            idx = len(subs)
            if self._anchor is not None and self._anchor in subs:
                idx = subs.index(self._anchor) + 1
            for sub in self._added:
                if sub not in subs:
                    subs.insert(idx, sub)
                    idx += 1
        for sub, _before, after in self._mutations:
            _restore(sub, after)
            self._ed._sync_times(sub)
        self._ed._finish_command(self._select, light=self._light)

    def undo(self) -> None:
        subs = self._ed._subs
        for sub in reversed(self._added):
            if sub in subs:
                subs.remove(sub)
        if self._removed:
            idx = len(subs)
            if self._anchor is not None and self._anchor in subs:
                idx = subs.index(self._anchor) + 1
            for sub in self._removed:
                if sub not in subs:
                    subs.insert(idx, sub)
                    idx += 1
        for sub, before, _after in self._mutations:
            _restore(sub, before)
            self._ed._sync_times(sub)
        self._ed._finish_command(self._select_undo, light=self._light)


class _ShiftDialog(QDialog):
    """Modal dialog for shifting selected lines."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Shift lines"))
        self.setStyleSheet(STYLESHEET)
        root = QVBoxLayout(self)
        form = QFormLayout()
        self._amount = QSpinBox()
        self._amount.setRange(-1_000_000, 1_000_000)
        self._amount.setValue(0)
        form.addRow(tr("Amount"), self._amount)
        self._unit = QComboBox()
        self._unit.addItem(tr("Frames"), "frames")
        self._unit.addItem(tr("Milliseconds"), "ms")
        form.addRow(tr("Unit"), self._unit)
        root.addLayout(form)
        hint = QLabel(
            tr(
                "Positive values move lines later; negative values move them earlier. "
                "Duration is preserved."
            )
        )
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        root.addWidget(hint)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("OK"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        root.addWidget(buttons)

    def amount(self) -> int:
        return int(self._amount.value())

    def unit(self) -> str:
        return str(self._unit.currentData() or "frames")


# ── Editor ───────────────────────────────────────────────────────────────────
class SubtitleEditor(QWidget):
    """Subtitle editor view (video preview + grid + line inspector)."""

    changed = Signal()
    closed = Signal()
    open_subtitle_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Editor")
        self.setStyleSheet(STYLESHEET)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._subs: list[ExtractedSub] = []
        self._subtitle_paths: list[Path] = []
        self._rows: list[ExtractedSub] = []
        self._fps = 25.0
        self._cap = None
        self._timeline = None
        self._frames = 1
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._loading = False
        self._play_until: int | None = None
        self._sort_col = _COL_START
        self._sort_desc = False

        self._undo = QUndoStack(self)
        self._undo.setUndoLimit(200)

        self._scrub = QTimer(self)
        self._scrub.setInterval(60)
        self._scrub.setSingleShot(True)
        self._scrub.timeout.connect(self._show_current_frame)

        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_t0, self._play_s0 = 0.0, None

        self._build()
        self._bind_shortcuts()

    # ── Public API ───────────────────────────────────────────────────────────
    def load(self, subs: list[ExtractedSub], fps: float, capture, timeline=None) -> None:
        """Load lines, video capture, and an optional PTS timeline."""
        self._set_playing(False)
        self._undo.clear()
        self._cache.clear()
        self._subs = subs if subs is not None else []
        self._fps = float(fps) or 25.0
        self._cap = capture
        self._timeline = timeline
        self._frames = self._count_frames()
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, self._frames - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._fill()
        if self._rows:
            self.select_subs([self._rows[0]])
            self.seek(self._rows[0].frame_start)
        else:
            self.seek(0)
            self._refresh_edit_area()

    def subs(self) -> list[ExtractedSub]:
        return self._subs

    def set_subtitle_files(self, paths: list[Path | str] | None) -> None:
        existing: list[Path] = []
        seen: set[str] = set()
        for raw in paths or []:
            candidate = Path(raw)
            key = os.path.normcase(str(candidate.resolve()))
            if key not in seen and candidate.is_file():
                seen.add(key)
                existing.append(candidate)
        self._subtitle_paths = existing
        self._open_sub_btn.setEnabled(bool(existing))
        if existing:
            names = ", ".join(p.name for p in existing)
            self._open_sub_btn.setToolTip(
                trf("Open generated file with default application:\n{}", names)
            )
        else:
            self._open_sub_btn.setToolTip(
                tr("Open generated .ass or .srt with the system default application")
            )

    def _open_subtitle_file(self, path: Path) -> bool:
        target = Path(path).resolve()
        if not target.is_file():
            QMessageBox.warning(
                self, tr("Open subtitle"), trf("File not found:\n{}", target)
            )
            return False
        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
        if not ok and hasattr(os, "startfile"):
            try:
                os.startfile(str(target))
                ok = True
            except OSError as exc:
                QMessageBox.warning(
                    self,
                    tr("Open subtitle"),
                    trf("Could not open {}:\n{}", target.name, exc),
                )
        return ok

    def _on_open_subtitle(self) -> None:
        files = [p for p in self._subtitle_paths if p.is_file()]
        if not files:
            self.open_subtitle_requested.emit()
            return
        if len(files) == 1:
            self._open_subtitle_file(files[0])
            return
        menu = QMenu(self)
        for path in files:
            menu.addAction(
                trf("Open {}", path.name),
                lambda _c=False, target=path: self._open_subtitle_file(target),
            )
        menu.exec(self._open_sub_btn.mapToGlobal(self._open_sub_btn.rect().bottomLeft()))

    def undo(self) -> None:
        self._undo.undo()

    def redo(self) -> None:
        self._undo.redo()

    def current_sub(self) -> ExtractedSub | None:
        row = self._table.currentRow()
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def selected_subs(self) -> list[ExtractedSub]:
        rows = {i.row() for i in self._table.selectedIndexes()}
        chosen = [self._rows[r] for r in rows if 0 <= r < len(self._rows)]
        return sorted(chosen, key=lambda s: (s.frame_start, s.frame_end))

    def select_subs(self, targets: list[ExtractedSub]) -> None:
        wanted = {id(s) for s in targets}
        self._loading = True
        try:
            self._table.clearSelection()
            first = -1
            for i, sub in enumerate(self._rows):
                if id(sub) in wanted:
                    if first < 0:
                        first = i
                    self._table.selectRow(i) if first == i else self._select_row_extra(i)
            if first >= 0:
                self._set_current_row(first)
                self._table.scrollToItem(self._table.item(first, 0))
        finally:
            self._loading = False
        self._refresh_edit_area()
        self._update_overlay()

    def seek(self, frame: int) -> None:
        self._set_playing(False)
        last = max(0, self._frames - 1)
        frame = max(0, min(int(frame), last))
        self._slider.blockSignals(True)
        self._slider.setValue(frame)
        self._slider.blockSignals(False)
        self._update_time_label()
        self._show_current_frame()

    def current_frame(self) -> int:
        return int(self._slider.value())

    # ── Construction ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self._build_top())
        split.addWidget(self._build_bottom())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

    def _build_top(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        self._back = QPushButton(tr("Back"))
        self._back.setToolTip(tr("Close the editor and go back to extraction"))
        self._back.clicked.connect(self._on_back)
        bar.addWidget(self._back)
        title = QLabel(tr("EDITOR"))
        title.setObjectName("Heading")
        bar.addWidget(title)
        self._count = QLabel("")
        self._count.setObjectName("Hint")
        bar.addWidget(self._count)
        bar.addStretch()
        self._open_sub_btn = QPushButton(tr("Open subtitle"))
        self._open_sub_btn.setToolTip(
            tr("Open generated .ass or .srt with the system default application")
        )
        self._open_sub_btn.clicked.connect(self._on_open_subtitle)
        self._open_sub_btn.setEnabled(False)
        bar.addWidget(self._open_sub_btn)
        self._help_btn = QPushButton(tr("Shortcuts"))
        self._help_btn.setObjectName("Icon")
        self._help_btn.setToolTip(tr(_HELP))
        self._help_btn.clicked.connect(self._show_help)
        bar.addWidget(self._help_btn)
        lay.addLayout(bar)

        self._preview = _Preview()
        self._preview.installEventFilter(self)
        lay.addWidget(self._preview, 1)

        from qiroocr.main_window import SeekSlider

        self._slider = SeekSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self._on_slider)
        self._slider.sliderPressed.connect(lambda: self._set_playing(False))
        self._slider.sliderReleased.connect(self._show_current_frame)
        self._slider.installEventFilter(self)
        lay.addWidget(self._slider)

        transport = QHBoxLayout()
        transport.setSpacing(6)
        self._time_lbl = QLabel("0:00:00.00")
        self._time_lbl.setObjectName("Mono")
        self._time_lbl.setMinimumWidth(96)
        transport.addWidget(self._time_lbl)

        self._nav: dict[str, QPushButton] = {}
        for key, text, tip, slot in (
            ("prev_sub", "⇤", tr("Previous line  (Ctrl+←)"), lambda: self._jump_line(-1)),
            ("prev_f", "◀|", tr("Previous frame  (←)"), lambda: self._step(-1)),
            ("play", "▶", tr("Play / pause  (Space)"), self._toggle_play),
            ("next_f", "|▶", tr("Next frame  (→)"), lambda: self._step(1)),
            ("next_sub", "⇥", tr("Next line  (Ctrl+→)"), lambda: self._jump_line(1)),
            ("play_line", tr("⏵ line"), tr("Play the current line  (Ctrl+P)"),
             self.play_current_line),
        ):
            btn = QPushButton(text)
            btn.setObjectName("Primary" if key == "play" else "Icon")
            btn.setToolTip(tip)
            if key != "play_line":
                btn.setFixedWidth(46 if key == "play" else 34)
            btn.clicked.connect(slot)
            transport.addWidget(btn)
            self._nav[key] = btn

        transport.addStretch()
        self._frame_lbl = QLabel(tr("frame 0 / 0"))
        self._frame_lbl.setObjectName("Hint")
        transport.addWidget(self._frame_lbl)
        lay.addLayout(transport)
        return pane

    def _build_bottom(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        tools = QHBoxLayout()
        tools.setSpacing(6)
        self._show_deleted = QCheckBox(tr("Show deleted"))
        self._show_deleted.setToolTip(tr("Show the lines marked as deleted"))
        self._show_deleted.toggled.connect(lambda _c: self._fill())
        tools.addWidget(self._show_deleted)
        self._restore_btn = QPushButton(tr("Restore"))
        self._restore_btn.setToolTip(tr("Restore the selected deleted lines"))
        self._restore_btn.clicked.connect(self.restore_selected)
        self._restore_btn.setEnabled(False)
        tools.addWidget(self._restore_btn)
        tools.addStretch()
        for text, tip, slot in (
            (tr("Join"), tr("Join the selected consecutive lines  (Ctrl+M)"), self.merge_selected),
            (tr("Split"), tr("Split at the cursor / current frame  (Ctrl+D)"), self.split_current),
            (tr("Duplicate"), tr("Duplicate the line  (Ctrl+Shift+D)"), self.duplicate_current),
            (tr("Insert"), tr("Insert an empty line at this frame  (Insert)"), self.insert_after_current),
            (tr("Delete"), tr("Delete or restore  (Del)"), self.delete_selected),
            (tr("Snap end"), tr("Set the end to the start of the next line  (Ctrl+Shift+S)"),
             self.snap_end_to_next),
            (tr("Shift…"), tr("Shift the selected lines  (Ctrl+I)"), self._open_shift),
        ):
            btn = QPushButton(text)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            tools.addWidget(btn)
        lay.addLayout(tools)

        self._table = QTableWidget(0, len(_COLS))
        self._table.setHorizontalHeaderLabels([tr(c) for c in _COLS])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(False)
        self._table.setWordWrap(False)
        self._table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._context_menu)
        self._table.itemSelectionChanged.connect(self._on_selection)
        self._table.cellDoubleClicked.connect(self._on_double_click)
        self._table.installEventFilter(self)
        self._table.viewport().installEventFilter(self)
        self._table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        hdr = self._table.horizontalHeader()
        hdr.setMinimumSectionSize(30)
        hdr.setStretchLastSection(False)
        for col in (0, _COL_START, _COL_END, _COL_DUR, _COL_CPS, _COL_CONF, _COL_SRC):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_TEXT, QHeaderView.ResizeMode.Interactive)
        self._table.setColumnWidth(_COL_TEXT, _TEXT_MIN)
        hdr.setSectionsClickable(True)
        hdr.sectionClicked.connect(self._sort_by)
        hdr.setSortIndicatorShown(True)
        hdr.setSortIndicator(self._sort_col, Qt.SortOrder.AscendingOrder)
        lay.addWidget(self._table, 1)

        lay.addWidget(self._build_edit_area())
        return pane

    def _build_edit_area(self) -> QWidget:
        box = QWidget()
        box.setObjectName("Inspector")
        row = QHBoxLayout(box)
        row.setContentsMargins(8, 8, 8, 8)
        row.setSpacing(10)

        left = QVBoxLayout()
        lbl = QLabel(tr("Text"))
        lbl.setObjectName("Heading")
        left.addWidget(lbl)
        self._text = QPlainTextEdit()
        self._text.setPlaceholderText(tr("Line text"))
        self._text.setTabChangesFocus(True)
        self._text.setUndoRedoEnabled(False)
        self._text.setMinimumHeight(72)
        self._text.textChanged.connect(self._on_text_typed)
        left.addWidget(self._text, 1)
        row.addLayout(left, 1)

        form = QFormLayout()
        form.setSpacing(6)
        self._start_time = QLineEdit()
        self._start_time.setPlaceholderText(tr("H:MM:SS.cc"))
        self._start_time.editingFinished.connect(lambda: self._commit_time("start"))
        self._start_frame = QSpinBox()
        self._start_frame.setRange(0, 10_000_000)
        self._start_frame.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self._start_frame.editingFinished.connect(lambda: self._commit_frame("start"))
        start_row = QHBoxLayout()
        start_row.addWidget(self._start_time, 1)
        start_row.addWidget(self._start_frame)
        start_here = QPushButton("[")
        start_here.setObjectName("Icon")
        start_here.setFixedWidth(28)
        start_here.setToolTip(tr("Start at the current frame  ([  or  Ctrl+3)"))
        start_here.clicked.connect(self.set_start_here)
        start_row.addWidget(start_here)
        start_w = QWidget()
        start_w.setLayout(start_row)
        form.addRow(tr("Start"), start_w)

        self._end_time = QLineEdit()
        self._end_time.setPlaceholderText(tr("H:MM:SS.cc"))
        self._end_time.editingFinished.connect(lambda: self._commit_time("end"))
        self._end_frame = QSpinBox()
        self._end_frame.setRange(0, 10_000_000)
        self._end_frame.editingFinished.connect(lambda: self._commit_frame("end"))
        end_row = QHBoxLayout()
        end_row.addWidget(self._end_time, 1)
        end_row.addWidget(self._end_frame)
        end_here = QPushButton("]")
        end_here.setObjectName("Icon")
        end_here.setFixedWidth(28)
        end_here.setToolTip(tr("End at the current frame  (]  or  Ctrl+4)"))
        end_here.clicked.connect(self.set_end_here)
        end_row.addWidget(end_here)
        end_w = QWidget()
        end_w.setLayout(end_row)
        form.addRow(tr("End"), end_w)

        self._dur_time = QLineEdit()
        self._dur_time.setPlaceholderText(tr("H:MM:SS.cc"))
        self._dur_time.editingFinished.connect(self._commit_duration)
        form.addRow(tr("Duration"), self._dur_time)

        self._cps_lbl = QLabel(tr("0.0 CPS"))
        self._cps_lbl.setObjectName("Mono")
        form.addRow(tr("CPS"), self._cps_lbl)
        row.addLayout(form)
        return box

    def _bind_shortcuts(self) -> None:
        def bind(keys: str, slot) -> None:
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

        bind("Ctrl+Z", self.undo)
        bind("Ctrl+Y", self.redo)
        bind("Ctrl+Shift+Z", self.redo)
        bind("Ctrl+D", self.split_current)
        bind("Ctrl+M", self.merge_selected)
        bind("Ctrl+Shift+D", self.duplicate_current)
        bind("Ctrl+I", self._open_shift)
        bind("Ctrl+Shift+S", self.snap_end_to_next)
        bind("Ctrl+P", self.play_current_line)
        bind("Ctrl+3", self.set_start_here)
        bind("Ctrl+4", self.set_end_here)
        bind("Ctrl+Left", lambda: self._jump_line(-1))
        bind("Ctrl+Right", lambda: self._jump_line(1))
        ins = QShortcut(QKeySequence(Qt.Key.Key_Insert), self._table)
        ins.activated.connect(self.insert_after_current)
        delete = QShortcut(QKeySequence(Qt.Key.Key_Delete), self._table)
        delete.activated.connect(self.delete_selected)

    def _show_help(self) -> None:
        QToolTip.showText(
            self._help_btn.mapToGlobal(QPoint(0, self._help_btn.height())),
            tr(_HELP), self._help_btn)

    def _on_back(self) -> None:
        self._set_playing(False)
        self.closed.emit()

    # ── Keyboard shortcuts (without stealing focus from the text field) ──────
    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and not self._typing():
            if self._handle_key(event):
                return True
        return super().eventFilter(obj, event)

    def _typing(self) -> bool:
        w = QApplication.focusWidget()
        return isinstance(w, (QLineEdit, QPlainTextEdit, QSpinBox, QAbstractSpinBox, QComboBox))

    def _handle_key(self, event) -> bool:
        key = event.key()
        mods = event.modifiers()
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        if key == Qt.Key.Key_Space and not ctrl:
            self._toggle_play()
            return True
        if key == Qt.Key.Key_Left and alt and shift:
            self.nudge_end(-1)
            return True
        if key == Qt.Key.Key_Right and alt and shift:
            self.nudge_end(1)
            return True
        if key == Qt.Key.Key_Left and alt:
            self.nudge_start(-1)
            return True
        if key == Qt.Key.Key_Right and alt:
            self.nudge_start(1)
            return True
        if key == Qt.Key.Key_Left and not ctrl:
            self._step(-1)
            return True
        if key == Qt.Key.Key_Right and not ctrl:
            self._step(1)
            return True
        if key == Qt.Key.Key_Up:
            self._jump_line(-1)
            return True
        if key == Qt.Key.Key_Down:
            self._jump_line(1)
            return True
        if key == Qt.Key.Key_BracketLeft and not ctrl:
            self.set_start_here()
            return True
        if key == Qt.Key.Key_BracketRight and not ctrl:
            self.set_end_here()
            return True
        return False

    # ── Table ────────────────────────────────────────────────────────────────
    def _visible(self) -> list[ExtractedSub]:
        if self._show_deleted.isChecked():
            rows = list(self._subs)
        else:
            rows = [s for s in self._subs if not s.deleted]
        keys = {
            0: lambda s: (s.frame_start, s.frame_end),
            _COL_START: lambda s: (s.frame_start, s.frame_end),
            _COL_END: lambda s: (s.frame_end, s.frame_start),
            _COL_DUR: lambda s: (s.frame_end - s.frame_start, s.frame_start),
            _COL_CPS: lambda s: (_cps(s, self._fps), s.frame_start),
            _COL_TEXT: lambda s: ((s.text or "").lower(), s.frame_start),
            _COL_CONF: lambda s: (float(s.confidence or 0), s.frame_start),
            _COL_SRC: lambda s: (s.source, s.frame_start),
        }
        key = keys.get(self._sort_col, keys[_COL_START])
        return sorted(rows, key=key, reverse=self._sort_desc)

    def _sort_by(self, column: int) -> None:
        if column == self._sort_col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = column
            self._sort_desc = False
        self._table.horizontalHeader().setSortIndicator(
            column, Qt.SortOrder.DescendingOrder if self._sort_desc
            else Qt.SortOrder.AscendingOrder)
        self._fill()

    def _fill(self) -> None:
        current = self.current_sub()
        selected = self.selected_subs()
        self._rows = self._visible()
        live = [s for s in self._subs if not s.deleted]
        gone = [s for s in self._subs if s.deleted]
        parts = [trf("{} lines", len(live))]
        if gone:
            parts.append(trf("{} removed", len(gone)))
        self._count.setText(" · ".join(parts) if self._subs else "")
        self._show_deleted.setText(
            trf("Show deleted ({})", len(gone)) if gone else tr("Show deleted")
        )
        self._show_deleted.setEnabled(bool(gone) or self._show_deleted.isChecked())

        self._loading = True
        try:
            self._table.setRowCount(len(self._rows))
            for row, sub in enumerate(self._rows):
                self._fill_row(row, sub)
            self._fit_text_column()
            wanted = selected or ([current] if current is not None else [])
            self._table.clearSelection()
            first = -1
            ids = {id(s) for s in wanted if s in self._rows}
            for i, sub in enumerate(self._rows):
                if id(sub) in ids:
                    if first < 0:
                        first = i
                    if first == i:
                        self._table.selectRow(i)
                    else:
                        self._select_row_extra(i)
            if first >= 0:
                self._set_current_row(first)
        finally:
            self._loading = False
        self._refresh_edit_area()
        self._update_overlay()
        self._update_restore_btn()

    def _fill_row(self, row: int, sub: ExtractedSub) -> None:
        start = sub.start_seconds(self._fps)
        end = sub.end_seconds(self._fps)
        values = [
            str(row + 1),
            format_ass(start),
            format_ass(end),
            format_ass(max(0.0, end - start)),
            f"{_cps(sub, self._fps):.1f}",
            (sub.text or "").replace("\n", " "),
            f"{float(sub.confidence or 0) * 100:.0f}%",
            tr(_SOURCE.get(sub.source, sub.source)),
        ]
        bg = QColor(_row_color(sub))
        tip = _flag_tooltip(sub)
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if col != _COL_TEXT:
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if sub.deleted:
                font = item.font()
                font.setStrikeOut(True)
                item.setFont(font)
                item.setForeground(QColor(C["muted"]))
            item.setBackground(bg)
            if tip:
                item.setToolTip(tip)
            self._table.setItem(row, col, item)

    def _refresh_row_of(self, sub: ExtractedSub) -> None:
        for i, candidate in enumerate(self._rows):
            if candidate is sub:
                self._loading = True
                try:
                    self._fill_row(i, sub)
                finally:
                    self._loading = False
                return

    def _select_row_extra(self, row: int) -> None:
        model = self._table.model()
        selection = self._table.selectionModel()
        if model is None or selection is None:
            return
        index = model.index(row, 0)
        selection.select(
            index,
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)

    def _set_current_row(self, row: int) -> None:
        model = self._table.model()
        selection = self._table.selectionModel()
        if model is None or selection is None:
            return
        selection.setCurrentIndex(
            model.index(row, 0), QItemSelectionModel.SelectionFlag.NoUpdate)

    def _fit_text_column(self) -> None:
        viewport = self._table.viewport().width()
        if viewport <= 0:
            return
        other = sum(self._table.columnWidth(c) for c in range(len(_COLS)) if c != _COL_TEXT)
        self._table.setColumnWidth(_COL_TEXT, max(_TEXT_MIN, viewport - other))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_text_column()

    def _on_selection(self) -> None:
        if self._loading:
            return
        self._refresh_edit_area()
        self._update_overlay()
        self._update_restore_btn()
        sub = self.current_sub()
        if sub is not None and len(self.selected_subs()) <= 1:
            self.seek(sub.frame_start)

    def _on_double_click(self, row: int, col: int) -> None:
        if not (0 <= row < len(self._rows)):
            return
        sub = self._rows[row]
        self.seek(sub.frame_end if col == _COL_END else sub.frame_start)

    def _context_menu(self, pos) -> None:
        chosen = self.selected_subs()
        if not chosen:
            return
        menu = QMenu(self)
        live = [s for s in chosen if not s.deleted]
        if len(live) >= 2:
            menu.addAction(tr("Join lines    Ctrl+M"), self.merge_selected)
        menu.addAction(tr("Split    Ctrl+D"), self.split_current)
        menu.addAction(tr("Duplicate    Ctrl+Shift+D"), self.duplicate_current)
        menu.addAction(tr("Insert    Insert"), self.insert_after_current)
        if live:
            menu.addAction(tr("Delete    Del"), self.delete_selected)
        dead = [s for s in chosen if s.deleted]
        if dead:
            menu.addAction(tr("Restore"), self.restore_selected)
        menu.addAction(tr("Snap end    Ctrl+Shift+S"), self.snap_end_to_next)
        menu.addAction(tr("Shift…    Ctrl+I"), self._open_shift)
        menu.addSeparator()
        menu.addAction(tr("Go to start"), lambda: self.seek(chosen[0].frame_start))
        menu.addAction(tr("Go to end"), lambda: self.seek(chosen[0].frame_end))
        menu.addAction(tr("Play line    Ctrl+P"), self.play_current_line)
        menu.exec(self._table.viewport().mapToGlobal(pos))

    def _update_restore_btn(self) -> None:
        dead = [s for s in self.selected_subs() if s.deleted]
        if not dead and self._show_deleted.isChecked():
            dead = [s for s in self._rows if s.deleted]
        self._restore_btn.setEnabled(bool(dead))
        self._restore_btn.setText(
            trf("Restore ({})", len(dead)) if dead else tr("Restore")
        )

    # ── Line inspector ───────────────────────────────────────────────────────
    def _refresh_edit_area(self) -> None:
        sub = self.current_sub()
        enabled = sub is not None and not sub.deleted
        for w in (self._text, self._start_time, self._end_time, self._dur_time,
                  self._start_frame, self._end_frame):
            w.setEnabled(enabled if w is not self._text else sub is not None)
        self._text.setReadOnly(sub is None or sub.deleted)
        self._loading = True
        try:
            if sub is None:
                self._text.setPlainText("")
                self._start_time.clear()
                self._end_time.clear()
                self._dur_time.clear()
                self._start_frame.setValue(0)
                self._end_frame.setValue(0)
                self._cps_lbl.setText(tr("0.0 CPS"))
            else:
                wanted = _display_text(sub)
                if self._text.toPlainText() != wanted:
                    self._text.setPlainText(wanted)
                self._write_times(sub)
        finally:
            self._loading = False

    def _write_times(self, sub: ExtractedSub) -> None:
        start = sub.start_seconds(self._fps)
        end = sub.end_seconds(self._fps)
        self._start_time.setText(format_ass(start))
        self._end_time.setText(format_ass(end))
        self._dur_time.setText(format_ass(max(0.0, end - start)))
        self._start_frame.blockSignals(True)
        self._end_frame.blockSignals(True)
        self._start_frame.setValue(int(sub.frame_start))
        self._end_frame.setValue(int(sub.frame_end))
        self._start_frame.blockSignals(False)
        self._end_frame.blockSignals(False)
        self._cps_lbl.setText(trf("{} CPS", f"{_cps(sub, self._fps):.1f}"))

    def _update_metrics(self, sub: ExtractedSub) -> None:
        self._cps_lbl.setText(trf("{} CPS", f"{_cps(sub, self._fps):.1f}"))
        start = sub.start_seconds(self._fps)
        end = sub.end_seconds(self._fps)
        self._dur_time.setText(format_ass(max(0.0, end - start)))

    def _on_text_typed(self) -> None:
        if self._loading:
            return
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        new = self._text.toPlainText()
        if new == (sub.text or ""):
            return

        def mutate(s: ExtractedSub) -> None:
            s.text = new
            s.source = "manual"
            s.edited = True
            s.validation_status = "review"

        self._push_mutation(
            tr("Edit text"), sub, mutate,
            light=True, merge_id=42, merge_key=id(sub),
            select=sub)

    def _commit_time(self, which: str) -> None:
        if self._loading:
            return
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        seconds = parse_ass(self._start_time.text() if which == "start" else self._end_time.text())
        frame = self._frame_from_seconds(seconds)
        if which == "end":
            # Displayed end time is exclusive; stored end frame is inclusive.
            frame = max(0, frame - 1) if seconds > 0 else frame
        self._set_frames(
            sub,
            frame if which == "start" else sub.frame_start,
            sub.frame_end if which == "start" else frame,
            tr("Start") if which == "start" else tr("End"),
        )

    def _commit_frame(self, which: str) -> None:
        if self._loading:
            return
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        start = int(self._start_frame.value()) if which == "start" else sub.frame_start
        end = int(self._end_frame.value()) if which == "end" else sub.frame_end
        self._set_frames(sub, start, end, tr("Start") if which == "start" else tr("End"))

    def _commit_duration(self) -> None:
        if self._loading:
            return
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        dur = parse_ass(self._dur_time.text())
        end_sec = sub.start_seconds(self._fps) + max(0.0, dur)
        end = max(sub.frame_start, self._frame_from_seconds(end_sec) - 1)
        self._set_frames(sub, sub.frame_start, end, tr("Duration"))

    # ── Operations ───────────────────────────────────────────────────────────
    def set_start_here(self) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        self._set_frames(sub, self.current_frame(), sub.frame_end, tr("Set start to frame"))

    def set_end_here(self) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        self._set_frames(sub, sub.frame_start, self.current_frame(), tr("Set end to frame"))

    def nudge_start(self, delta: int) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        self._set_frames(sub, sub.frame_start + int(delta), sub.frame_end, tr("Move start"))

    def nudge_end(self, delta: int) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        self._set_frames(sub, sub.frame_start, sub.frame_end + int(delta), tr("Move end"))

    def snap_end_to_next(self) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        nxt = self._next_after(sub)
        if nxt is None or nxt.frame_start <= sub.frame_start:
            return
        self._set_frames(sub, sub.frame_start, nxt.frame_start - 1, tr("Snap end"))

    def split_current(self) -> None:
        sub = self.current_sub()
        if sub is None or sub.deleted:
            return
        display = self._text.toPlainText() if self._text.toPlainText() else (sub.text or "")
        pos = self._text.textCursor().position()
        pos = max(0, min(pos, len(display)))
        left, right = display[:pos], display[pos:]
        here = self.current_frame()
        if sub.frame_start < here <= sub.frame_end:
            split_at = here
        else:
            split_at = sub.frame_start + max(1, (sub.frame_end - sub.frame_start + 1) // 2)
            split_at = min(max(sub.frame_start + 1, split_at), sub.frame_end)
        if sub.frame_end <= sub.frame_start:
            split_at = sub.frame_start
        _ensure_original(sub)
        before = _state(sub)
        old_end = sub.frame_end
        new = ExtractedSub.from_dict(sub.to_dict())
        new.original = {}
        new.lens_text = ""
        new.lens_status = ""
        new.group_undo = None
        new.deleted = False
        new.removed_by = ""
        new.text = right
        new.paddle_text = right
        new.frame_start = split_at
        new.frame_end = old_end
        new.best_frame = split_at
        new.source = "manual"
        new.edited = True
        _ensure_original(new)
        self._sync_times(new)

        def mutate(s: ExtractedSub) -> None:
            s.text = left
            s.paddle_text = left
            s.frame_end = max(s.frame_start, split_at - 1) if split_at > s.frame_start else s.frame_start
            s.source = "manual"
            s.edited = True
            s.validation_status = "review"

        after_parent = self._preview_mutation(sub, before, mutate)
        self._undo.push(_EditCommand(
            self, tr("Split"), [(sub, before, after_parent)],
            added=[new], anchor=sub, select=sub))

    def merge_selected(self) -> None:
        chosen = [s for s in self.selected_subs() if not s.deleted]
        if len(chosen) < 2:
            return
        chosen = sorted(chosen, key=lambda s: (s.frame_start, s.frame_end))
        survivor = chosen[0]
        others = chosen[1:]
        joined = "".join(s.text or "" for s in chosen)
        _ensure_original(survivor)
        mutations = []
        before = _state(survivor)
        start = min(s.frame_start for s in chosen)
        end = max(s.frame_end for s in chosen)

        def mutate(s: ExtractedSub) -> None:
            s.frame_start = start
            s.frame_end = end
            s.text = joined
            s.source = "manual"
            s.edited = True
            s.validation_status = "review"

        mutations.append((survivor, before, self._preview_mutation(survivor, before, mutate)))
        for other in others:
            _ensure_original(other)
            b = _state(other)
            a = dict(b)
            a["deleted"] = True
            a["removed_by"] = "grouped"
            mutations.append((other, b, a))
        self._undo.push(_EditCommand(self, tr("Join"), mutations, select=survivor))

    def duplicate_current(self) -> None:
        sub = self.current_sub()
        if sub is None:
            return
        new = ExtractedSub.from_dict(sub.to_dict())
        new.original = {}
        new.deleted = False
        new.removed_by = ""
        new.source = "manual"
        new.edited = True
        _ensure_original(new)
        self._sync_times(new)
        self._undo.push(_EditCommand(
            self, tr("Duplicate"), added=[new], anchor=sub, select=new))

    def insert_after_current(self) -> None:
        here = self.current_frame()
        current = self.current_sub()
        duration = max(1, int(round(self._fps)))
        last = max(0, self._frames - 1)
        new = ExtractedSub(
            zone_id=current.zone_id if current else "",
            zone_name=current.zone_name if current else "",
            style_name=current.style_name if current else "",
            frame_start=here,
            frame_end=min(here + duration - 1, last),
            text="",
            confidence=1.0,
            best_frame=here,
            source="manual",
            edited=True,
        )
        _ensure_original(new)
        self._sync_times(new)
        self._undo.push(_EditCommand(
            self, tr("Insert"), added=[new], anchor=current, select=new))

    def delete_selected(self) -> None:
        chosen = self.selected_subs()
        if not chosen:
            return
        mutations = []
        for sub in chosen:
            _ensure_original(sub)
            before = _state(sub)
            after = dict(before)
            if sub.deleted:
                after["deleted"] = False
                after["removed_by"] = ""
            else:
                after["deleted"] = True
                after["removed_by"] = "manual"
            if before == after:
                continue
            mutations.append((sub, before, after))
        if mutations:
            title = tr("Restore") if chosen[0].deleted else tr("Delete")
            self._undo.push(_EditCommand(self, title, mutations, select=chosen[0]))

    def restore_selected(self) -> None:
        chosen = [s for s in self.selected_subs() if s.deleted]
        if not chosen and self._show_deleted.isChecked():
            chosen = [s for s in self._rows if s.deleted]
        if not chosen:
            return
        mutations = []
        for sub in chosen:
            _ensure_original(sub)
            before = _state(sub)
            after = dict(before)
            after["deleted"] = False
            after["removed_by"] = ""
            mutations.append((sub, before, after))
        self._undo.push(_EditCommand(self, tr("Restore"), mutations, select=chosen[0]))

    def shift_selected(self, amount: int, unit: str = "frames") -> None:
        chosen = [s for s in self.selected_subs() if not s.deleted] or (
            [self.current_sub()] if self.current_sub() and not self.current_sub().deleted else [])
        chosen = [s for s in chosen if s is not None]
        if not chosen or not amount:
            return
        if unit == "ms":
            delta = int(round((amount / 1000.0) * self._fps))
        else:
            delta = int(amount)
        if not delta:
            return
        min_start = min(s.frame_start for s in chosen)
        if min_start + delta < 0:
            delta = -min_start
        last = max(0, self._frames - 1)
        max_end = max(s.frame_end for s in chosen)
        if max_end + delta > last:
            delta = last - max_end
        if not delta:
            return
        mutations = []
        for sub in chosen:
            _ensure_original(sub)
            before = _state(sub)
            after = dict(before)
            after["frame_start"] = sub.frame_start + delta
            after["frame_end"] = sub.frame_end + delta
            after["edited"] = True
            mutations.append((sub, before, after))
        self._undo.push(_EditCommand(self, tr("Shift"), mutations, select=chosen[0]))

    def _open_shift(self) -> None:
        dialog = _ShiftDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.shift_selected(dialog.amount(), dialog.unit())

    def play_current_line(self) -> None:
        sub = self.current_sub()
        if sub is None:
            return
        self.seek(sub.frame_start)
        self._play_until = int(sub.frame_end)
        self._set_playing(True)

    # ── Frame updates ────────────────────────────────────────────────────────
    def _set_frames(self, sub: ExtractedSub, start: int, end: int, title: str) -> None:
        last = max(0, self._frames - 1)
        start = max(0, min(int(start), last))
        end = max(0, min(int(end), last))
        if start > end:
            start_titles = {
                "Start",
                "Set start to frame",
                "Move start",
                tr("Start"),
                tr("Set start to frame"),
                tr("Move start"),
            }
            if title in start_titles:
                end = start
            else:
                start = end
        if start == sub.frame_start and end == sub.frame_end:
            self._write_times(sub)
            return
        _ensure_original(sub)
        before = _state(sub)

        def mutate(s: ExtractedSub) -> None:
            s.frame_start = start
            s.frame_end = end
            s.edited = True
            s.validation_status = "review"

        after = self._preview_mutation(sub, before, mutate)
        self._undo.push(_EditCommand(self, title, [(sub, before, after)], select=sub))

    def _preview_mutation(self, sub: ExtractedSub, before: dict, mutate) -> dict:
        mutate(sub)
        self._sync_times(sub)
        after = _state(sub)
        _restore(sub, before)
        return after

    def _push_mutation(self, title: str, sub: ExtractedSub, mutate, *,
                       light: bool = False, merge_id: int = -1, merge_key: int = 0,
                       select: ExtractedSub | None = None) -> None:
        _ensure_original(sub)
        before = _state(sub)
        after = self._preview_mutation(sub, before, mutate)
        if after == before:
            return
        self._undo.push(_EditCommand(
            self, title, [(sub, before, after)], select=select or sub,
            light=light, merge_id=merge_id, merge_key=merge_key))

    def _finish_command(self, select: ExtractedSub | None, light: bool = False) -> None:
        if light:
            sub = select or self.current_sub()
            if sub is not None:
                self._refresh_row_of(sub)
                wanted = _display_text(sub)
                if self._text.toPlainText() != wanted:
                    self._loading = True
                    try:
                        self._text.setPlainText(wanted)
                    finally:
                        self._loading = False
                self._update_metrics(sub)
                self._update_overlay()
            self.changed.emit()
            return
        self._fill()
        if select is not None and select in self._rows:
            self.select_subs([select])
        self.changed.emit()

    def _sync_times(self, sub: ExtractedSub) -> None:
        if self._timeline is not None and hasattr(self._timeline, "apply"):
            self._timeline.apply(sub)
            return
        fps = self._fps or 25.0
        sub.start_time = sub.frame_start / fps
        sub.end_time = (sub.frame_end + 1) / fps

    def _next_after(self, sub: ExtractedSub) -> ExtractedSub | None:
        later = [s for s in self._subs
                 if not s.deleted and s is not sub and s.frame_start > sub.frame_start]
        return min(later, key=lambda s: s.frame_start) if later else None

    # ── Video ────────────────────────────────────────────────────────────────
    def _count_frames(self) -> int:
        if self._timeline is not None and getattr(self._timeline, "times", None):
            n = len(self._timeline.times)
            if n:
                return n
        cap = self._cap
        if cap is not None:
            getter = getattr(cap, "get", None)
            if callable(getter):
                try:
                    n = int(getter(_FRAME_COUNT) or 0)
                    if n > 0:
                        return n
                except Exception:
                    pass
            inner = getattr(cap, "timeline", None)
            if inner is not None and getattr(inner, "times", None):
                n = len(inner.times)
                if n:
                    return n
        if self._subs:
            return max(s.frame_end for s in self._subs) + 2
        return 1

    def _seconds_of(self, frame: int) -> float:
        if self._timeline is not None and hasattr(self._timeline, "seconds"):
            try:
                return float(self._timeline.seconds(frame))
            except Exception:
                pass
        cap = self._cap
        inner = getattr(cap, "timeline", None) if cap is not None else None
        if inner is not None and hasattr(inner, "seconds"):
            try:
                return float(inner.seconds(frame))
            except Exception:
                pass
        return frame / self._fps if self._fps else 0.0

    def _frame_from_seconds(self, seconds: float) -> int:
        if self._timeline is not None and hasattr(self._timeline, "index"):
            try:
                return int(self._timeline.index(seconds))
            except Exception:
                pass
        return int(round(float(seconds) * self._fps)) if self._fps else 0

    def _on_slider(self, _value: int) -> None:
        self._update_time_label()
        self._scrub.start()

    def _update_time_label(self) -> None:
        frame = self.current_frame()
        self._time_lbl.setText(format_ass(self._seconds_of(frame)))
        self._frame_lbl.setText(trf("frame {} / {}", frame, max(0, self._frames - 1)))

    def _show_current_frame(self) -> None:
        frame = self.current_frame()
        bgr = self._decode(frame)
        if bgr is not None:
            self._preview.set_frame(bgr)
        self._update_overlay()

    def _decode(self, frame: int) -> np.ndarray | None:
        if frame in self._cache:
            self._cache.move_to_end(frame)
            return self._cache[frame]
        cap = self._cap
        if cap is None:
            return None
        try:
            cap.set(_POS_FRAMES, frame)
            ok, bgr = cap.read()
        except Exception:
            return None
        if not ok or bgr is None:
            return None
        self._cache[frame] = bgr
        while len(self._cache) > _CACHE:
            self._cache.popitem(last=False)
        return bgr

    def _toggle_play(self) -> None:
        if self._typing():
            return
        self._play_until = None
        self._set_playing(not self._play_timer.isActive())

    def _set_playing(self, playing: bool) -> None:
        if playing and (self._cap is None or self._frames <= 1):
            return
        if playing:
            nxt = min(self.current_frame() + 1, self._frames - 1)
            try:
                self._cap.set(_POS_FRAMES, nxt)
            except Exception:
                pass
            # Use a wall clock: adding decoding and painting time to each frame
            # interval would slow playback (see MainWindow._set_playing).
            from time import perf_counter
            timeline = getattr(self._cap, "timeline", None)
            self._play_t0 = perf_counter()
            self._play_s0 = timeline.seconds(self.current_frame()) if timeline is not None else None
            interval = int(500 / self._fps) if self._fps else 20
            self._play_timer.start(max(4, interval))
            self._nav["play"].setText("⏸")
        else:
            self._play_timer.stop()
            self._nav["play"].setText("▶")
            self._play_until = None

    def _on_play_tick(self) -> None:
        if self._cap is None:
            self._set_playing(False)
            return
        from time import perf_counter
        current = self.current_frame()
        value = min(current + 1, self._slider.maximum())
        timeline = getattr(self._cap, "timeline", None)
        if timeline is not None and self._play_s0 is not None:
            elapsed = perf_counter() - self._play_t0
            value = min(self._slider.maximum(), max(0, timeline.index(self._play_s0 + elapsed + 1e-6) - 1))
            if self._play_until is not None:
                value = min(value, self._play_until)
            if value <= current:
                if self._play_until is not None and current >= self._play_until:
                    self._set_playing(False)
                return                          # Next frame is not due yet.
            if value - current > 1.5 * (self._fps or 25):
                # When far behind, resynchronize the clock instead of jumping ahead.
                self._play_t0, self._play_s0 = perf_counter(), timeline.seconds(current)
                value = current + 1
            try:
                for _ in range(value - current - 1):   # Decode without converting or painting.
                    if not self._cap.grab():
                        break
            except Exception:
                pass
        if self._play_until is not None and value > self._play_until:
            self._set_playing(False)
            return
        try:
            ok, frame = self._cap.read()
        except Exception:
            ok, frame = False, None
        if not ok or frame is None:
            self._set_playing(False)
            return
        self._slider.blockSignals(True)
        self._slider.setValue(value)
        self._slider.blockSignals(False)
        self._update_time_label()
        self._preview.set_frame(frame)
        self._cache[value] = frame
        while len(self._cache) > _CACHE:
            self._cache.popitem(last=False)
        self._update_overlay()
        if value >= self._slider.maximum() or (
                self._play_until is not None and value >= self._play_until):
            self._set_playing(False)

    def _step(self, delta: int) -> None:
        self.seek(self.current_frame() + int(delta))

    def _jump_line(self, direction: int) -> None:
        if not self._rows:
            return
        row = self._table.currentRow()
        dest = 0 if row < 0 else row + int(direction)
        if not (0 <= dest < len(self._rows)):
            return
        self._table.selectRow(dest)
        self._set_current_row(dest)

    def _update_overlay(self) -> None:
        sub = self.current_sub()
        self._preview.set_subtitle("" if sub is None else _display_text(sub))

    def hideEvent(self, event) -> None:
        self._set_playing(False)
        super().hideEvent(event)
