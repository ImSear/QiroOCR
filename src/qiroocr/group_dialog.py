"""Review ambiguous bursts that may represent a single line.

Selecting a group jumps the video preview to its frame and draws the burst
siblings so you can verify visually whether they belong to one subtitle.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from qiroocr.cleanup import language
from qiroocr.extraction import grouping
from qiroocr.extraction.grouping import Burst
from qiroocr.i18n import tr, trf
from qiroocr.theme import C, ensure_app_stylesheet


class GroupDialog(QDialog):
    """Show suggested bursts and apply confirmed selections."""

    burst_focused = Signal(object)   # Selected burst for the preview.

    def __init__(self, bursts: list[Burst], fps: float, cfg, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Grouping suggestions"))
        ensure_app_stylesheet(self)
        self.setMinimumSize(720, 540)
        self._bursts = list(bursts)
        self._fps = fps or 25.0
        self._profile = language.profile_of(cfg)
        self._applied: list[Burst] = []
        self._pending = list(self._bursts)
        self._build()
        self._reload()

    # ── Construction ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(9)

        intro = QLabel(
            tr(
                "OCR sometimes splits one line into several events lasting a few frames. "
                "The events in these bursts are consecutive and share characters, so they are "
                "probably one phrase. Choose the correct text and group them — everything is "
                "reversible."
            )
        )
        intro.setObjectName("Hint")
        intro.setWordWrap(True)
        root.addWidget(intro)

        body = QHBoxLayout()
        body.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(5)
        left.addWidget(QLabel(tr("Detected bursts:")))
        self._list = QListWidget()
        self._list.setMinimumWidth(210)
        self._list.currentRowChanged.connect(self._on_row)
        left.addWidget(self._list, 1)
        body.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(6)
        self._detail = QLabel("")
        self._detail.setObjectName("Hint")
        self._detail.setWordWrap(True)
        right.addWidget(self._detail)

        self._members = QTableWidget(0, 4)
        self._members.setHorizontalHeaderLabels(
            [tr("Start"), tr("End"), tr("Text"), tr("Conf.")]
        )
        self._members.verticalHeader().setVisible(False)
        self._members.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._members.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._members.horizontalHeader().setStretchLastSection(False)
        right.addWidget(self._members, 1)

        pick = QHBoxLayout()
        pick.setSpacing(6)
        pick.addWidget(QLabel(tr("Resulting text:")))
        self._choice = QComboBox()
        self._choice.setMinimumWidth(120)
        self._choice.currentIndexChanged.connect(self._on_choice)
        pick.addWidget(self._choice)
        self._text = QLineEdit()
        self._text.setToolTip(tr("You can enter a value that is not listed"))
        pick.addWidget(self._text, 1)
        right.addLayout(pick)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(7)
        self._status = QLabel("")
        self._status.setObjectName("Hint")
        buttons.addWidget(self._status, 1)

        self._skip_btn = QPushButton(tr("Discard"))
        self._skip_btn.setToolTip(tr("Leave this burst ungrouped"))
        self._skip_btn.clicked.connect(self._skip)
        buttons.addWidget(self._skip_btn)

        self._all_btn = QPushButton(tr("Group all"))
        self._all_btn.setToolTip(tr("Apply the proposed text to all pending bursts"))
        self._all_btn.clicked.connect(self._apply_all)
        buttons.addWidget(self._all_btn)

        self._apply_btn = QPushButton(tr("Group"))
        self._apply_btn.setObjectName("Primary")
        self._apply_btn.clicked.connect(self._apply_current)
        buttons.addWidget(self._apply_btn)

        self._close_btn = QPushButton(tr("Close"))
        self._close_btn.clicked.connect(self.accept)
        buttons.addWidget(self._close_btn)
        root.addLayout(buttons)

    # ── Data ─────────────────────────────────────────────────────────────────
    def _reload(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for burst in self._pending:
            texts = " / ".join(t for t in burst.texts() if t)[:34]
            pieces = trf("{} pieces", len(burst.members))
            item = QListWidgetItem(
                f"{_timestamp(burst.frame_start / self._fps)}   {pieces}\n{texts}"
            )
            self._list.addItem(item)
        self._list.blockSignals(False)

        has = bool(self._pending)
        for widget in (
            self._apply_btn,
            self._skip_btn,
            self._all_btn,
            self._choice,
            self._text,
        ):
            widget.setEnabled(has)
        if has:
            self._list.setCurrentRow(0)
        else:
            self._members.setRowCount(0)
            self._detail.setText(tr("No bursts left to review."))
            self._choice.clear()
            self._text.clear()
        self._update_status()

    def _update_status(self) -> None:
        done = len(self._applied)
        left = len(self._pending)
        parts = []
        if done:
            parts.append(trf("{} grouped", done))
        parts.append(trf("{} pending", left))
        self._status.setText(" · ".join(parts))

    def _current(self) -> Burst | None:
        row = self._list.currentRow()
        return self._pending[row] if 0 <= row < len(self._pending) else None

    def _on_row(self, _row: int) -> None:
        burst = self._current()
        if burst is None:
            return

        self._detail.setText(
            trf(
                "Zone <b>{}</b> · {} fragments in {:.2f} s · {}",
                burst.zone_name,
                len(burst.members),
                burst.span_seconds(self._fps),
                tr(burst.reason),
            )
        )

        self._members.setRowCount(len(burst.members))
        for row, member in enumerate(burst.members):
            values = [
                _timestamp(member.start_seconds(self._fps)),
                _timestamp(member.end_seconds(self._fps)),
                member.text,
                f"{member.confidence * 100:.0f}%",
            ]
            junk = language.is_suspicious(member.text, self._profile)
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if junk:
                    # Dim fragments in the wrong language; they cannot win.
                    item.setForeground(QColor(C["muted"]))
                    item.setToolTip(
                        tr("Not in the expected language: not selected as the resulting text.")
                    )
                if col != 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._members.setItem(row, col, item)
        self._members.resizeColumnsToContents()
        self._members.horizontalHeader().setStretchLastSection(True)

        # The selection proposed by the automatic grouper.
        best = grouping.pick_representative(burst, self._profile)
        self._choice.blockSignals(True)
        self._choice.clear()
        for member in burst.members:
            if member.text:
                self._choice.addItem(member.text, member.text)
        index = self._choice.findData(best.text)
        self._choice.setCurrentIndex(max(0, index))
        self._choice.blockSignals(False)
        self._text.setText(best.text)

        self.burst_focused.emit(burst)

    def _on_choice(self, _index: int) -> None:
        data = self._choice.currentData()
        if data:
            self._text.setText(data)

    # ── Actions ──────────────────────────────────────────────────────────────
    def _apply_current(self) -> None:
        burst = self._current()
        if burst is None:
            return
        self._apply(burst, self._text.text().strip())
        self._pending.remove(burst)
        self._reload()

    def _apply_all(self) -> None:
        for burst in list(self._pending):
            best = grouping.pick_representative(burst, self._profile)
            self._apply(burst, best.text)
        self._pending.clear()
        self._reload()

    def _apply(self, burst: Burst, text: str) -> None:
        chosen = next((m for m in burst.members if m.text == text), None)
        if chosen is None:
            chosen = grouping.pick_representative(burst, self._profile)
        grouping.apply_group(burst, chosen, text or None)
        self._applied.append(burst)

    def _skip(self) -> None:
        burst = self._current()
        if burst is None:
            return
        self._pending.remove(burst)
        self._reload()

    # ── Result ───────────────────────────────────────────────────────────────
    def applied_count(self) -> int:
        return len(self._applied)

    def pending(self) -> list[Burst]:
        """Return discarded or untouched groups for later review."""
        return list(self._pending)


def _color(hex_value: str) -> QColor:
    return QColor(hex_value)


def _timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:d}:{m:02d}:{s:02d}.{ms // 10:02d}"
