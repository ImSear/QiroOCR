"""Review extracted subtitles before export.

Follows a quality-coded review table pattern so uncertain results stand out.
Row color reflects OCR confidence, flags, and validation status, which also
determine what gets reread with Google Lens:

* selecting a line seeks the preview to its starting frame;
* when multiple readings exist (PaddleOCR, Lens, OneJev, Gemini), the *Source*
  column lets you choose which one to export, line by line or in bulk;
* text can be edited manually in place.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import tr, trf
from qiroocr.models import ExtractedSub
from qiroocr.session import display_flag, normalize_legacy
from qiroocr.theme import C

_COLS = ["#", "Zone", "Start", "End", "Text", "Conf.", "Source"]
_COL_ZONE = 1
_COL_TEXT = 4
_COL_SOURCE = 6
_TEXT_MIN = 180        # Minimum usable text column width.

_SOURCE_LABEL = {
    "paddle": "PaddleOCR",
    "lens": "Lens",
    "manual": "Manual",
    "onejev": "OneJev",
    "gemini": "Gemini",
}

_KIND_LABEL = {"dialogue": "Dialogue", "sign": "Sign"}
_STATUS_LABEL = {
    "confirmed": "Confirmed",
    "review": "Review",
    "pending": "Pending",
    "rejected": "Discarded based on visual evidence",
    "quarantined": "Set aside for review",
    "failed": "Failed",
}


class ResultsPanel(QWidget):
    seek_requested = Signal(int)         # Preview frame to seek to.
    selection_changed = Signal(object)   # Selected ExtractedSub (or None).
    edited = Signal()
    cleanup_requested = Signal()
    suggestions_requested = Signal()
    lens_retry_requested = Signal()
    overlay_toggled = Signal(bool)
    merge_requested = Signal(list)       # Merge these lines into one.

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._subs: list[ExtractedSub] = []
        self._rows: list[ExtractedSub] = []
        self._fps = 25.0
        self._low_conf = 85.0
        self._loading = False
        self._suggestions = 0
        # Display sort column and direction; export always uses time order.
        self._sort_col = 2               # Start time.
        self._sort_desc = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        self.setObjectName("Results")

        head = QHBoxLayout()
        head.setSpacing(6)
        title = QLabel(tr("RESULTS"))
        title.setObjectName("Heading")
        head.addWidget(title)
        self._count = QLabel("")
        self._count.setObjectName("Hint")
        head.addWidget(self._count)
        head.addStretch()

        self._zone_filter = QComboBox()
        self._zone_filter.setToolTip(tr("Show only lines from one zone"))
        self._zone_filter.setMinimumWidth(150)
        self._zone_filter.currentIndexChanged.connect(lambda _i: self._fill())
        head.addWidget(self._zone_filter)

        self._only_low = QCheckBox(tr("Uncertain only"))
        self._only_low.setToolTip(
            tr("Show only lines below the confidence threshold configured for Lens.")
        )
        self._only_low.toggled.connect(lambda _c: self._fill())
        head.addWidget(self._only_low)

        self._kind_filter = QComboBox()
        self._kind_filter.setToolTip(tr("Filter by event type"))
        self._kind_filter.addItem(tr("Type: all"), "")
        self._kind_filter.addItem(tr("Dialogue"), "dialogue")
        self._kind_filter.addItem(tr("Sign"), "sign")
        self._kind_filter.currentIndexChanged.connect(lambda _i: self._fill())
        head.addWidget(self._kind_filter)

        self._val_filter = QComboBox()
        self._val_filter.setToolTip(tr("Filter by OneJev validation status"))
        self._val_filter.addItem(tr("Validation: all"), "")
        self._val_filter.addItem(tr("Confirmed"), "confirmed")
        self._val_filter.addItem(tr("Review"), "review")
        self._val_filter.addItem(tr("Pending"), "pending")
        self._val_filter.addItem(tr("Failed"), "failed")
        self._val_filter.currentIndexChanged.connect(lambda _i: self._fill())
        head.addWidget(self._val_filter)
        root.addLayout(head)

        # Second row: bulk toggles and subtitle overlay preview.
        tools = QHBoxLayout()
        tools.setSpacing(6)
        # Keep labels short so the row fits cleanly; details live in tooltips.
        self._show_deleted = QCheckBox(tr("Deleted"))
        self._show_deleted.setToolTip(
            tr("Show lines discarded by language cleanup or grouping. They can be restored.")
        )
        self._show_deleted.toggled.connect(lambda _c: self._fill())
        tools.addWidget(self._show_deleted)

        self._overlay_check = QCheckBox(tr("Show subtitle"))
        self._overlay_check.setToolTip(
            tr(
                "Draws the selected line over the frame in its style, with the other lines in its "
                "burst overlaid in gray.\nDrag it to move it; the corner handle changes the font "
                "size."
            )
        )
        self._overlay_check.toggled.connect(self.overlay_toggled.emit)
        tools.addWidget(self._overlay_check)
        tools.addStretch()
        root.addLayout(tools)

        # Separate row prevents action buttons from clipping checkbox labels.
        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addStretch()

        self._restore_btn = QPushButton(tr("Restore"))
        self._restore_btn.setToolTip(
            tr("Restore the deleted lines currently displayed to the file")
        )
        self._restore_btn.clicked.connect(self._restore_visible)
        self._restore_btn.setVisible(False)
        tools.addWidget(self._restore_btn)

        self._orig_btn = QPushButton(tr("Original"))
        self._orig_btn.setToolTip(
            tr("Restores the text from before validation. Click again to switch back.")
        )
        self._orig_btn.clicked.connect(self._restore_original_visible)
        self._orig_btn.setVisible(False)
        tools.addWidget(self._orig_btn)

        self._suggest_btn = QPushButton(tr("Suggestions"))
        self._suggest_btn.setToolTip(
            tr("Bursts of short consecutive lines that could be merged into one")
        )
        self._suggest_btn.clicked.connect(self.suggestions_requested.emit)
        self._suggest_btn.setVisible(False)
        tools.addWidget(self._suggest_btn)

        # Shown only when Lens did not respond for at least one line.
        self._retry_btn = QPushButton(tr("Retry Lens"))
        self._retry_btn.setObjectName("Warn")
        self._retry_btn.setToolTip(
            tr("Resend only failed or pending lines to Google Lens")
        )
        self._retry_btn.clicked.connect(self.lens_retry_requested.emit)
        self._retry_btn.setVisible(False)
        tools.addWidget(self._retry_btn)

        self._clean_btn = QPushButton(tr("Clean up"))
        self._clean_btn.setToolTip(
            tr(
                "Language cleanup: finds lines that are not in the expected language and "
                "verifies them with Google Lens"
            )
        )
        self._clean_btn.clicked.connect(self.cleanup_requested.emit)
        tools.addWidget(self._clean_btn)
        root.addLayout(tools)

        # Bulk source switch: shown only when alternative readings exist.
        self._bulk = QWidget()
        bulk = QHBoxLayout(self._bulk)
        bulk.setContentsMargins(0, 0, 0, 0)
        bulk.setSpacing(6)
        self._bulk_lbl = QLabel("")
        self._bulk_lbl.setObjectName("Hint")
        # Shrink instead of pushing action buttons out of view.
        self._bulk_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                     QSizePolicy.Policy.Preferred)
        bulk.addWidget(self._bulk_lbl, 1)
        self._use_lens = QPushButton(tr("Lens for all"))
        self._use_lens.setToolTip(
            tr("Use the Google Lens reading for all visible lines that have one")
        )
        self._use_lens.clicked.connect(lambda: self._apply_all("lens"))
        self._use_paddle = QPushButton(tr("PaddleOCR for all"))
        self._use_paddle.setToolTip(
            tr("Revert to the PaddleOCR reading for all visible lines")
        )
        self._use_paddle.clicked.connect(lambda: self._apply_all("paddle"))
        bulk.addWidget(self._use_lens)
        bulk.addWidget(self._use_paddle)
        self._bulk.setVisible(False)
        root.addWidget(self._bulk)

        # Selection bar: shown only when one or more rows are selected.
        self._sel_bar = QWidget()
        selbar = QHBoxLayout(self._sel_bar)
        selbar.setContentsMargins(0, 0, 0, 0)
        selbar.setSpacing(6)
        self._sel_lbl = QLabel("")
        self._sel_lbl.setObjectName("Hint")
        self._sel_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                    QSizePolicy.Policy.Preferred)
        selbar.addWidget(self._sel_lbl, 1)
        self._merge_btn = QPushButton(tr("Group"))
        self._merge_btn.setToolTip(
            tr(
                "Merges selected lines into one: combines their time spans and lets you "
                "choose which text to keep"
            )
        )
        self._merge_btn.clicked.connect(self._request_merge)
        selbar.addWidget(self._merge_btn)
        self._delete_btn = QPushButton(tr("Delete"))
        self._delete_btn.setObjectName("Danger")
        self._delete_btn.setToolTip(
            tr(
                'Removes selected lines from the file (Del). They remain in "Deleted" '
                "and can be restored."
            )
        )
        self._delete_btn.clicked.connect(self._delete_selected)
        selbar.addWidget(self._delete_btn)
        self._sel_bar.setVisible(False)
        root.addWidget(self._sel_bar)

        self.table = QTableWidget(0, len(_COLS))
        self.table.setHorizontalHeaderLabels([tr(c) for c in _COLS])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        # Multiple selection supports merging and bulk removal.
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(False)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemClicked.connect(self._on_item_clicked)
        # Selecting a line seeks the preview to its first frame.
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu)

        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setWordWrap(False)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

        hdr = self.table.horizontalHeader()
        hdr.setMinimumSectionSize(30)
        hdr.setStretchLastSection(False)
        for col in (0, 2, 3, 5):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        # Interactive columns allow resizing and scrolling; Stretch can make the
        # text column unreadable. _fit_text_column allocates spare space.
        for col, width in ((_COL_ZONE, 92), (_COL_TEXT, _TEXT_MIN), (_COL_SOURCE, 92)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, width)
        # Sort the backing list and repaint: Qt sortItems would break positional bindings.
        hdr.setSectionsClickable(True)
        hdr.sectionClicked.connect(self._sort_by)
        hdr.setSortIndicatorShown(True)
        hdr.setSortIndicator(self._sort_col, Qt.SortOrder.AscendingOrder)
        root.addWidget(self.table, 1)

        QShortcut(QKeySequence(Qt.Key.Key_Delete), self.table,
                  activated=self._delete_selected)

        self._empty = QLabel(
            tr(
                "Subtitles will appear here when you run extraction.\n"
                "Selecting a line jumps to that point in the video; you can edit the text "
                "manually. Select several lines to group or delete them."
            )
        )
        self._empty.setObjectName("Hint")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setWordWrap(True)
        root.addWidget(self._empty)
        self._show_empty(True)

    # ── Population ───────────────────────────────────────────────────────────
    def set_results(self, subs: list[ExtractedSub], fps: float, low_conf: float) -> None:
        self._subs = subs
        self._fps = fps or 25.0
        self._low_conf = low_conf
        self._rebuild_zone_filter()
        self._fill()

    def clear(self) -> None:
        self._subs = []
        self._rebuild_zone_filter()
        self._fill()

    def subs(self) -> list[ExtractedSub]:
        return self._subs

    def _rebuild_zone_filter(self) -> None:
        names: list[str] = []
        for sub in self._subs:
            if sub.zone_name not in names:
                names.append(sub.zone_name)
        self._zone_filter.blockSignals(True)
        self._zone_filter.clear()
        self._zone_filter.addItem(tr("All zones"), "")
        for name in names:
            count = sum(1 for s in self._subs if s.zone_name == name)
            self._zone_filter.addItem(f"{name}  ({count})", name)
        self._zone_filter.blockSignals(False)
        # A zone filter is unnecessary with only one zone.
        self._zone_filter.setVisible(len(names) > 1)

    def _visible(self) -> list[ExtractedSub]:
        # Show removed lines only when requested.
        if self._show_deleted.isChecked():
            rows = [s for s in self._subs if s.deleted]
        else:
            rows = [s for s in self._subs if not s.deleted]
        zone = self._zone_filter.currentData()
        if zone:
            rows = [s for s in rows if s.zone_name == zone]
        if self._only_low.isChecked():
            rows = [
                s for s in rows
                if s.confidence * 100 < self._low_conf
                or s.flagged
                or s.validation_status in ("review", "failed")
            ]
        kind = self._kind_filter.currentData()
        if kind:
            rows = [s for s in rows if _event_kind(s) == kind]
        status = self._val_filter.currentData()
        if status:
            rows = [s for s in rows if _validation_status(s) == status]
        return self._sorted(rows)

    def _sorted(self, rows: list[ExtractedSub]) -> list[ExtractedSub]:
        """Sort for display, using start time as a tie-breaker within each group."""
        keys = {
            0: lambda s: (s.frame_start, s.frame_end),
            1: lambda s: (s.zone_name.lower(), s.frame_start),
            2: lambda s: (s.frame_start, s.frame_end),
            3: lambda s: (s.frame_end, s.frame_start),
            4: lambda s: (s.text.lower(), s.frame_start),
            5: lambda s: (s.confidence, s.frame_start),
            6: lambda s: (s.source, s.frame_start),
        }
        key = keys.get(self._sort_col, keys[2])
        return sorted(rows, key=key, reverse=self._sort_desc)

    def _sort_by(self, column: int) -> None:
        """Sort by the clicked header, reversing direction on a repeat click."""
        if column == self._sort_col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = column
            self._sort_desc = False
        self.table.horizontalHeader().setSortIndicator(
            column, Qt.SortOrder.DescendingOrder if self._sort_desc
            else Qt.SortOrder.AscendingOrder)
        self._fill()

    def set_suggestions(self, count: int) -> None:
        """Update the number of bursts awaiting review in the suggestions dialog."""
        self._suggestions = max(0, int(count))
        self._suggest_btn.setText(trf("Suggestions ({})", self._suggestions))
        self._suggest_btn.setVisible(self._suggestions > 0)

    def set_overlay_checked(self, on: bool) -> None:
        self._overlay_check.blockSignals(True)
        self._overlay_check.setChecked(bool(on))
        self._overlay_check.blockSignals(False)

    def select_sub(self, sub: ExtractedSub) -> bool:
        """Select a visible line for previous/next navigation."""
        for row, candidate in enumerate(self._rows):
            if candidate is sub:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                return True
        return False

    def current_sub(self) -> ExtractedSub | None:
        row = self.table.currentRow()
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def selected_subs(self) -> list[ExtractedSub]:
        """Return selected lines in video order."""
        rows = {i.row() for i in self.table.selectedIndexes()}
        subs = [self._rows[r] for r in rows if 0 <= r < len(self._rows)]
        return sorted(subs, key=lambda s: (s.frame_start, s.frame_end))

    # ── Manual removal and merging ───────────────────────────────────────────
    def _delete_selected(self) -> None:
        """Remove selected lines from the export, reversibly."""
        chosen = self.selected_subs()
        if not chosen:
            return
        changed = 0
        for sub in chosen:
            if sub.deleted:
                sub.restore()           # Delete restores already removed lines.
            else:
                sub.discard("manual")
            changed += 1
        if changed:
            self._fill()
            self.edited.emit()

    def _request_merge(self) -> None:
        chosen = [s for s in self.selected_subs() if not s.deleted]
        if len(chosen) >= 2:
            self.merge_requested.emit(chosen)

    def _context_menu(self, pos) -> None:
        chosen = self.selected_subs()
        if not chosen:
            return
        menu = QMenu(self)
        live = [s for s in chosen if not s.deleted]
        if len(live) >= 2:
            menu.addAction(
                trf("Group {} lines into one", len(live)),
                self._request_merge,
            )
        if live:
            menu.addAction(
                trf("Delete {} line(s)   Del", len(live)),
                self._delete_selected,
            )
        dead = [s for s in chosen if s.deleted]
        if dead:
            menu.addAction(
                trf("Restore {} line(s)", len(dead)),
                self._delete_selected,
            )
        with_orig = [s for s in chosen if _has_original(s)]
        if with_orig:
            menu.addAction(
                trf("Restore original ({})", len(with_orig)),
                lambda: self._restore_original_subs(with_orig),
            )
        onejev_ready = [s for s in chosen if _onejev_text(s) and s.source != "onejev"]
        if len(onejev_ready) == 1:
            menu.addAction(
                tr("Use the OneJev reading"),
                lambda: self._use_onejev(onejev_ready[0]),
            )
        if len(chosen) == 1 and chosen[0].has_choice():
            sub = chosen[0]
            other = sub.other_source()
            menu.addAction(
                trf("Use the reading from {}", tr(_SOURCE_LABEL.get(other, other))),
                lambda: self._swap_source(sub),
            )
        if not menu.isEmpty():
            menu.exec(self.table.viewport().mapToGlobal(pos))

    def _swap_source(self, sub: ExtractedSub) -> None:
        other = sub.other_source()
        if other and sub.use_source(other):
            self._fill()
            self.edited.emit()

    def _restore_visible(self) -> None:
        """Restore visible removed lines to the export."""
        restored = 0
        for sub in list(self._rows):
            if sub.deleted:
                sub.restore()
                restored += 1
        if restored:
            self._fill()
            self.edited.emit()

    def _restore_original_visible(self) -> None:
        self._restore_original_subs(list(self._rows))

    def _restore_original_subs(self, subs: list[ExtractedSub]) -> None:
        changed = 0
        for sub in subs:
            if _swap_original(sub):
                changed += 1
        if changed:
            self._fill()
            self.edited.emit()

    def _use_onejev(self, sub: ExtractedSub) -> None:
        text = _onejev_text(sub)
        if not text:
            return
        if not _has_original(sub):
            sub.original = {
                "text": sub.text, "source": sub.source, "edited": sub.edited,
            }
        sub.text = text
        sub.source = "onejev"
        self._fill()
        self.edited.emit()

    def _fill(self) -> None:
        self._rows = self._visible()
        self._show_empty(not self._subs)

        live = [s for s in self._subs if not s.deleted]
        gone = [s for s in self._subs if s.deleted]
        low = sum(
            1 for s in live
            if s.confidence * 100 < self._low_conf
            or s.flagged
            or s.validation_status in ("review", "failed")
        )
        zones = len({s.zone_name for s in live})
        parts = [trf("{} lines", len(live)), trf("{} uncertain", low)]
        if zones > 1:
            parts.insert(1, trf("{} zones", zones))
        if gone:
            parts.append(trf("{} removed", len(gone)))
        self._count.setText("(" + " · ".join(parts) + ")" if self._subs else "")

        self._show_deleted.setText(
            trf("Deleted ({})", len(gone)) if gone else tr("Deleted")
        )
        self._show_deleted.setEnabled(bool(gone))
        showing_deleted = self._show_deleted.isChecked() and bool(self._rows)
        self._restore_btn.setVisible(showing_deleted)
        if showing_deleted:
            self._restore_btn.setText(trf("Restore ({})", len(self._rows)))

        with_orig = sum(1 for s in self._rows if _has_original(s))
        self._orig_btn.setVisible(with_orig > 0 and not showing_deleted)
        if with_orig:
            self._orig_btn.setText(trf("Original ({})", with_orig))

        # Retry unanswered Lens requests without repeating the expensive OCR step.
        retryable = sum(1 for s in self._subs if s.needs_lens_retry())
        self._retry_btn.setVisible(retryable > 0)
        if retryable:
            self._retry_btn.setText(trf("Retry Lens ({})", retryable))

        with_choice = sum(1 for s in live if s.has_choice())
        self._bulk.setVisible(with_choice > 0)
        if with_choice:
            self._bulk_lbl.setText(
                trf(
                    '{} with two readings · click "Source" to switch between them',
                    with_choice,
                )
            )

        self._fit_text_column()
        self._loading = True
        try:
            self.table.setRowCount(len(self._rows))
            for row, sub in enumerate(self._rows):
                self._fill_row(row, sub)
        finally:
            self._loading = False

    def _fill_row(self, row: int, sub: ExtractedSub) -> None:
        conf_pct = sub.confidence * 100
        values = [
            str(row + 1),
            sub.zone_name,
            _timestamp(sub.start_seconds(self._fps)),
            _timestamp(sub.end_seconds(self._fps)),
            sub.text,
            f"{conf_pct:.0f}%",
            _source_text(sub),
        ]
        bg = QColor(_row_color(conf_pct, self._low_conf, sub))

        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            if col == _COL_TEXT and not sub.deleted:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                item.setToolTip(_text_tooltip(sub))
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if col == _COL_TEXT and sub.deleted:
                item.setToolTip(_removed_tooltip(sub))
            if col == _COL_SOURCE:
                item.setToolTip(_source_tooltip(sub))
                if sub.has_choice() and not sub.deleted:
                    item.setForeground(QColor(C["accent"]))
            if col in (0, 2, 3, 5):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if sub.deleted:
                # Strike through and dim lines excluded from export.
                font = item.font()
                font.setStrikeOut(True)
                item.setFont(font)
                item.setForeground(QColor(C["muted"]))
            elif sub.flagged:
                # Put the flag reason first so it is immediately visible.
                existing = item.toolTip()
                item.setToolTip(_flag_tooltip(sub) + ("\n\n" + existing if existing else ""))
            item.setBackground(bg)
            self.table.setItem(row, col, item)

    def _refresh_row(self, row: int) -> None:
        if not (0 <= row < len(self._rows)):
            return
        self._loading = True
        try:
            self._fill_row(row, self._rows[row])
        finally:
            self._loading = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_text_column()
        QTimer.singleShot(0, self._fit_text_column)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_text_column)

    def _fit_text_column(self) -> None:
        """Give the text column spare width without going below its minimum."""
        viewport = self.table.viewport().width()
        if viewport <= 0:
            return
        others = sum(self.table.columnWidth(c) for c in range(len(_COLS))
                     if c != _COL_TEXT)
        self.table.setColumnWidth(_COL_TEXT, max(_TEXT_MIN, viewport - others))

    def _show_empty(self, empty: bool) -> None:
        self._empty.setVisible(empty)
        self.table.setVisible(not empty)

    # ── Interaction ──────────────────────────────────────────────────────────
    def _on_selection(self) -> None:
        """Seek to the first frame of a selected line."""
        if self._loading:
            return
        chosen = self.selected_subs()
        self._update_selection_bar(chosen)

        # Do not seek on every click during multiple selection.
        row = self.table.currentRow()
        sub = self._rows[row] if 0 <= row < len(self._rows) else None
        if sub is not None and len(chosen) <= 1:
            self.seek_requested.emit(sub.frame_start)
        self.selection_changed.emit(sub)

    def _update_selection_bar(self, chosen: list[ExtractedSub]) -> None:
        live = [s for s in chosen if not s.deleted]
        self._sel_bar.setVisible(bool(chosen))
        if not chosen:
            return
        self._merge_btn.setEnabled(len(live) >= 2)
        self._delete_btn.setEnabled(bool(chosen))
        self._delete_btn.setText(tr("Restore") if not live else tr("Delete"))
        if len(chosen) == 1:
            self._sel_lbl.setText(tr("1 line selected · Del deletes it"))
        else:
            span = ""
            if live:
                a = _timestamp(live[0].start_seconds(self._fps))
                b = _timestamp(live[-1].end_seconds(self._fps))
                span = f" · {a} → {b}"
            self._sel_lbl.setText(trf("{} lines selected{}", len(chosen), span))

    def _on_item_clicked(self, item: QTableWidgetItem) -> None:
        """Toggle between alternative readings when the Source cell is clicked."""
        if self._loading or item.column() != _COL_SOURCE:
            return
        row = item.row()
        if not (0 <= row < len(self._rows)):
            return
        sub = self._rows[row]
        other = sub.other_source()
        if other is None:
            return
        sub.use_source(other)
        self._refresh_row(row)
        self.edited.emit()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading or item.column() != _COL_TEXT:
            return
        row = item.row()
        if not (0 <= row < len(self._rows)):
            return
        sub = self._rows[row]
        new_text = item.text()
        if new_text == sub.text:
            return
        # An exact manual rewrite of a known reading counts as choosing it.
        if new_text == sub.paddle_text:
            sub.use_source("paddle")
        elif sub.lens_text and new_text == sub.lens_text:
            sub.use_source("lens")
        elif _onejev_text(sub) and new_text == _onejev_text(sub):
            if not _has_original(sub):
                sub.original = {
                    "text": sub.paddle_text or sub.text,
                    "source": "paddle",
                    "edited": False,
                }
            sub.text = new_text
            sub.source = "onejev"
        else:
            sub.set_manual(new_text)
        self._refresh_row(row)
        self.edited.emit()

    def _apply_all(self, source: str) -> None:
        """Choose the same reading for every visible line that has it."""
        changed = 0
        for sub in self._rows:
            if source in sub.alternatives() and sub.use_source(source):
                changed += 1
        self._fill()
        if changed:
            self.edited.emit()


def _source_text(sub: ExtractedSub) -> str:
    label = tr(_SOURCE_LABEL.get(sub.source, sub.source))
    if sub.needs_lens_retry():
        return f"{label}  ⚠"     # Lens did not respond for this line.
    if sub.has_choice():
        return f"{label}  ⇄"     # Alternative available: the cell is clickable.
    return label


def _source_tooltip(sub: ExtractedSub) -> str:
    if sub.deleted:
        return _removed_tooltip(sub)
    if sub.needs_lens_retry():
        reason = tr("not attempted") if sub.lens_status == "pending" else tr("failed")
        detail = f"\n{sub.lens_error}" if sub.lens_error else ""
        return trf(
            "Google Lens {} for this line, so the PaddleOCR reading is "
            'retained.{}\n\nClick "Retry Lens" to retry only these lines.',
            reason,
            detail,
        )
    if sub.source == "onejev":
        extra = _evidence_tooltip(sub)
        body = tr("Reading accepted by OneJev.")
        if extra:
            return body + "\n\n" + "\n".join(extra)
        return body
    if not sub.has_choice():
        if sub.lens_text:
            return tr("Google Lens confirmed the PaddleOCR reading.")
        if _onejev_text(sub):
            return tr("A OneJev reading is available: right-click to use it.")
        return tr("Only the PaddleOCR reading is available.")
    other = sub.other_source()
    alt = sub.alternatives().get(other, "")
    return trf(
        'Click to use the text recognized by {}:\n"{}"',
        tr(_SOURCE_LABEL.get(other, other)),
        alt,
    )


_REMOVED_REASON = {
    "language_review": "OneJev finds no visual support for this isolated symbol or letter in several frames. Set aside for review.",
    "no_visible_text": "OneJev confirmed the absence of text in several frames.",
    "visual_review": "Set aside after visual review of the video.",
    "language": "Google Lens read nothing there: the text was not in the expected language.",
    "grouped": "Merged with another line in the same burst.",
    "credits": "Part of the end credits: a sequence of very short lines with roles and names.",
    "fade_residue": "Remnant of the neighboring line as it appears or fades letter by letter.",
    "textless_flash": "Brief 1-2 frame flash with no visible text.",
    "verified_duplicate": "Exact spatial and temporal duplicate of another line.",
    "out_of_style": "Flash outside the subtitle baseline.",
    "scene_text": "On-screen sign, logo, or visual noise without dialogue support.",
    "manual": "You deleted it manually.",
}


def _removed_tooltip(sub: ExtractedSub) -> str:
    removed_by = normalize_legacy({"removed_by": sub.removed_by})["removed_by"]
    reason = _REMOVED_REASON.get(removed_by, "Deleted.")
    return (
        tr(reason)
        + "\n\n"
        + tr('This line will not be written to the file. Use "Restore" to bring it back.')
    )


def _flag_tooltip(sub: ExtractedSub) -> str:
    flag = normalize_legacy({"flagged": sub.flagged})["flagged"]
    if flag == "Language mismatch":
        return tr(
            "Neither PaddleOCR nor Lens reads the expected language here.\n"
            "It could be a real sign or name: review it."
        )
    return display_flag(sub.flagged) if flag else tr("Flagged for review.")


def _text_tooltip(sub: ExtractedSub) -> str:
    lines = [f"PaddleOCR: {sub.paddle_text}"]
    if sub.lens_text:
        lines.append(f"Lens: {sub.lens_text}")
    onejev = _onejev_text(sub)
    if onejev:
        lines.append(f"OneJev: {onejev}")
    if sub.source == "manual":
        lines.append(f"{tr('Manual')}: {sub.text}")
    kind = _event_kind(sub)
    if kind:
        lines.append(trf("Type: {}", tr(_KIND_LABEL.get(kind, kind))))
    status = _validation_status(sub)
    if status:
        lines.append(trf("Validation: {}", tr(_STATUS_LABEL.get(status, status))))
    extra = _evidence_tooltip(sub)
    if extra:
        lines.append("")
        lines.extend(extra)
    lines.append("")
    lines.append(tr("Double-click to edit the text."))
    if _has_original(sub):
        lines.append(tr('"Original" toggles between the current and previous readings.'))
    return "\n".join(lines)


def _severe_flag(sub) -> bool:
    """Identify serious warnings; pending visual or boundary review is only advisory."""
    flag = normalize_legacy({"flagged": getattr(sub, "flagged", "") or ""})["flagged"]
    mild = (
        "visual validation pending",
        "timing boundaries need review",
        "timing boundaries to review",
    )
    parts = [p.strip() for p in flag.split(";") if p.strip()]
    return any(p not in mild for p in parts)


def _row_color(conf_pct: float, low_conf: float, sub: ExtractedSub) -> str:
    if sub.deleted:
        return C["panel"]        # Excluded from export: no quality color.
    if _severe_flag(sub):
        return C["row_bad"]      # For example, no engine found the expected language.
    if sub.flagged:
        return C["row_warn"]     # Pending validation or boundary review.
    status = _validation_status(sub)
    if status == "failed":
        return C["row_bad"]
    if status == "review":
        return C["row_warn"]
    if sub.source == "manual":
        return C["row_warn"]
    if sub.has_choice():
        return C["row_warn"]     # Engine disagreement warrants review.
    if conf_pct < low_conf * 0.75:
        return C["row_bad"]
    if conf_pct < low_conf:
        return C["row_warn"]
    return C["row_ok"]


def _timestamp(seconds: float) -> str:
    """Format ``H:MM:SS.cc`` at the centisecond precision stored in ASS."""
    total_cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(total_cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _event_kind(sub: ExtractedSub) -> str:
    kind = getattr(sub, "event_kind", None)
    if kind:
        return str(kind)
    val = getattr(sub, "validation", None)
    if isinstance(val, dict) and val.get("kind"):
        return str(val.get("kind"))
    return "dialogue"


def _validation_status(sub: ExtractedSub) -> str:
    status = getattr(sub, "validation_status", None)
    if status:
        return str(status)
    val = getattr(sub, "validation", None)
    if isinstance(val, dict):
        return str(val.get("status") or "")
    return ""


def _onejev_text(sub: ExtractedSub) -> str:
    text = getattr(sub, "onejev_text", "") or ""
    if text:
        return str(text)
    cands = getattr(sub, "candidates", None)
    if isinstance(cands, list):
        for item in cands:
            if isinstance(item, dict) and item.get("text"):
                return str(item["text"])
    return ""


def _has_original(sub: ExtractedSub) -> bool:
    original = getattr(sub, "original", None)
    return isinstance(original, dict) and bool(original)


def _swap_original(sub: ExtractedSub) -> bool:
    """Swap current text with ``sub.original``, making the action reversible."""
    original = getattr(sub, "original", None)
    if not isinstance(original, dict) or not original:
        return False
    snapshot = sub.snapshot()
    sub.restore_original()
    sub.original = snapshot
    return True


def _evidence_tooltip(sub: ExtractedSub) -> list[str]:
    """Return validation evidence from the subtitle's actual dictionaries and lists."""
    lines: list[str] = []
    validation = getattr(sub, "validation", None)
    if isinstance(validation, dict) and validation:
        lines.append(tr("Validation (evidence):"))
        lines.extend(_fmt_mapping(validation, limit=12))
    candidates = getattr(sub, "candidates", None)
    if isinstance(candidates, list) and candidates:
        lines.append(trf("Candidates ({}):", len(candidates)))
        for item in candidates[:8]:
            if isinstance(item, dict):
                lines.extend(_fmt_mapping(item, indent=1, limit=6))
            else:
                lines.append(f"  {item}")
        if len(candidates) > 8:
            lines.append(trf("  … {} more", len(candidates) - 8))
    original = getattr(sub, "original", None)
    if isinstance(original, dict) and original:
        lines.append(f"{tr('Original')}:")
        lines.extend(_fmt_mapping(original, limit=8))
    position = getattr(sub, "position", None)
    if isinstance(position, (list, tuple)) and len(position) >= 2:
        lines.append(trf("Position: {}, {}", position[0], position[1]))
    elif position:
        lines.append(trf("Position: {}", position))
    track = getattr(sub, "track", None)
    if isinstance(track, list) and track:
        lines.append(trf("Track ({}):", len(track)))
        for item in track[:6]:
            if isinstance(item, dict):
                lines.extend(_fmt_mapping(item, indent=1, limit=5))
            else:
                lines.append(f"  {item}")
        if len(track) > 6:
            lines.append(trf("  … {} more", len(track) - 6))
    return lines


def _fmt_mapping(data: dict, indent: int = 0, limit: int = 10) -> list[str]:
    pad = "  " * (indent + 1)
    lines: list[str] = []
    items = list(data.items())
    for key, value in items[:limit]:
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in list(value.items())[:4])
        elif isinstance(value, list):
            value = f"[{len(value)}]"
        text = str(value)
        if len(text) > 80:
            text = text[:77] + "…"
        lines.append(f"{pad}{key}: {text}")
    if len(items) > limit:
        lines.append(trf("{}… {} more", pad, len(items) - limit))
    return lines
