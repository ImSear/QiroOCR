"""Zone sidebar with an editable card for each zone.

Each card exposes per-zone settings: the bounding rectangle (in pixels,
synchronized with canvas dragging), whether to use the global time range or
custom segments, and the subtitle style exported to the .ass file.
"""
from __future__ import annotations

from PySide6.QtCore import QTime, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import tr, trf
from qiroocr.models import ALIGNMENTS, Preset, Zone
from qiroocr.theme import C, NO_ARROWS


_CHIP_CACHE: dict[tuple[str, int], QPixmap] = {}


def color_chip(color: str, size: int = 12) -> QPixmap:
    """Color swatch identifying a zone in the list (cached)."""
    key = (str(color), int(size))
    cached = _CHIP_CACHE.get(key)
    if cached is not None:
        return cached
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(QColor(color))
    p.drawRoundedRect(0, 0, size - 1, size - 1, 3, 3)
    p.end()
    _CHIP_CACHE[key] = pix
    return pix


class ZoneCard(QFrame):
    """A zone card that emits ``changed`` when the user edits any field."""

    changed = Signal(str)          # Zone ID: changes require repainting and saving.
    selected = Signal(str)
    delete_requested = Signal(str)
    duplicate_requested = Signal(str)
    style_requested = Signal(str)
    # Current player time in seconds, supplied by the window for the "here" buttons.
    time_provider = None

    def __init__(self, zone: Zone, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.zone = zone
        self._loading = False
        self.setObjectName("Card")
        self._build()
        self.refresh()

    # ── Construction ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(7)

        # Header: color, name, and actions.
        head = QHBoxLayout()
        head.setSpacing(6)
        self._chip = QLabel()
        self._chip.setFixedWidth(14)
        head.addWidget(self._chip)

        self._name = QLineEdit()
        self._name.setPlaceholderText(tr("Zone name"))
        self._name.textEdited.connect(self._on_name)
        head.addWidget(self._name, 1)

        for text, tip, slot in (
            ("Aa", tr("Subtitle style for this zone"), self._emit_style),
            ("⧉", tr("Duplicate zone"), self._emit_duplicate),
            ("✕", tr("Delete zone"), self._emit_delete),
        ):
            b = QPushButton(text)
            b.setObjectName("Icon")
            b.setToolTip(tip)
            b.setFixedWidth(30)
            b.clicked.connect(slot)
            head.addWidget(b)
        root.addLayout(head)

        # Rectangle, synchronized both ways with the canvas.
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        self._spins: dict[str, QSpinBox] = {}
        for col, key in enumerate(("x", "y", "w", "h")):
            lbl = QLabel(key.upper())
            lbl.setObjectName("Hint")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            spin = QSpinBox()
            spin.setRange(0, 100000)
            spin.setStyleSheet(NO_ARROWS)
            spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # No separate minimum: four fields must fit in the panel width.
            spin.setMinimumWidth(0)
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            spin.valueChanged.connect(self._on_rect)
            grid.addWidget(lbl, 0, col)
            grid.addWidget(spin, 1, col)
            self._spins[key] = spin
        root.addLayout(grid)

        flags = QHBoxLayout()
        flags.setSpacing(10)
        self._enabled = QCheckBox(tr("Include"))
        self._enabled.setToolTip(tr("Process this zone during extraction"))
        self._enabled.toggled.connect(self._on_enabled)
        self._global_time = QCheckBox(tr("Global time"))
        self._global_time.setToolTip(tr("Use the global time range instead of a custom one"))
        self._global_time.toggled.connect(self._on_global_time)
        flags.addWidget(self._enabled)
        flags.addWidget(self._global_time)
        flags.addStretch()
        root.addLayout(flags)

        # Per-zone times are shown only when global time is disabled:
        # a permanently disabled row would waste space and confuse users.
        # Multiple segments are supported (e.g. 2-20 and 23-30), each with its
        # own row and remove button.
        self._times_row = QWidget()
        times_box = QVBoxLayout(self._times_row)
        times_box.setContentsMargins(0, 0, 0, 0)
        times_box.setSpacing(4)
        self._ranges_box = QVBoxLayout()
        self._ranges_box.setContentsMargins(0, 0, 0, 0)
        self._ranges_box.setSpacing(4)
        times_box.addLayout(self._ranges_box)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(0, 0, 0, 0)
        add_row.setSpacing(5)
        self._add_range = QPushButton(tr("+ Add segment"))
        self._add_range.setObjectName("Icon")
        self._add_range.setToolTip(
            tr(
                "Another time interval for this zone: only the specified segments are "
                "analyzed; the rest is skipped."
            )
        )
        self._add_range.clicked.connect(self._on_add_range)
        add_row.addStretch()
        add_row.addWidget(self._add_range)
        times_box.addLayout(add_row)
        root.addWidget(self._times_row)

        self._range_rows: list[dict] = []

        self._style_lbl = QLabel()
        self._style_lbl.setObjectName("Hint")
        self._style_lbl.setWordWrap(True)
        root.addWidget(self._style_lbl)

    # ── Model → widgets ──────────────────────────────────────────────────────
    def refresh(self) -> None:
        """Populate widgets from the zone without emitting signals."""
        self._loading = True
        try:
            self._chip.setPixmap(color_chip(self.zone.color))
            if self._name.text() != self.zone.name:
                self._name.setText(self.zone.name)
            for key in ("x", "y", "w", "h"):
                self._spins[key].setValue(getattr(self.zone, key))
            self._enabled.setChecked(self.zone.enabled)
            self._global_time.setChecked(self.zone.use_global_time)
            self._rebuild_ranges()
            self._times_row.setVisible(not self.zone.use_global_time)
            self._refresh_style_label()
        finally:
            self._loading = False

    # ── Time ranges ──────────────────────────────────────────────────────────
    def _zone_ranges(self) -> list[tuple[str, str]]:
        """Return stored ranges without normalizing them yet.

        Normalizing while typing could merge or discard temporarily invalid ranges;
        normalization happens when ranges are saved or read for extraction.
        """
        if self.zone.ranges:
            return [(r.get("start", "00:00:00"), r.get("end", ""))
                    for r in self.zone.ranges]
        return [(self.zone.time_start or "00:00:00", self.zone.time_end or "")]

    def _rebuild_ranges(self, force: bool = False) -> None:
        """Rebuild range rows only when their count differs from the model.

        Rebuilding on every refresh destroyed the QTimeEdit that emitted the change,
        losing focus mid-edit and removing newly added rows.
        """
        targets = self._zone_ranges()
        if not force and len(targets) == len(self._range_rows):
            for entry, (start, end) in zip(self._range_rows, targets):
                for widget, value in ((entry["start"], start), (entry["end"], end)):
                    if widget.hasFocus():
                        continue           # Do not overwrite an edit in progress.
                    new_time = _to_qtime(value or "00:00:00")
                    if widget.time() != new_time:
                        widget.setTime(new_time)
            self._update_range_buttons()
            return

        while self._ranges_box.count():
            item = self._ranges_box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._range_rows = []
        for start, end in targets:
            self._add_range_row(start, end)
        self._update_range_buttons()

    def _add_range_row(self, start: str, end: str) -> None:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(5)

        t_start, t_end = QTimeEdit(), QTimeEdit()
        for label, widget, value in (
            (tr("Start"), t_start, start),
            (tr("End"), t_end, end),
        ):
            lbl = QLabel(label)
            lbl.setObjectName("Hint")
            widget.setDisplayFormat("HH:mm:ss.zzz")
            widget.setMinimumWidth(0)
            # No spin arrows: the narrow row needs the width for the full timestamp.
            widget.setStyleSheet(NO_ARROWS)
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            widget.setTime(_to_qtime(value or "00:00:00"))
            widget.timeChanged.connect(self._on_times)
            lay.addWidget(lbl)
            lay.addWidget(widget, 1)
            here = QPushButton("◉")
            here.setObjectName("Icon")
            here.setToolTip(trf("{} of this zone at the frame you are viewing", label))
            here.clicked.connect(lambda _c=False, w=widget: self._mark_here(w))
            lay.addWidget(here)

        remove = QPushButton("✕")
        remove.setObjectName("Icon")
        remove.setToolTip(tr("Remove this segment"))
        remove.clicked.connect(lambda _c=False, w=row: self._remove_range(w))
        lay.addWidget(remove)

        self._ranges_box.addWidget(row)
        self._range_rows.append({"widget": row, "start": t_start, "end": t_end,
                                 "remove": remove})

    def _mark_here(self, widget) -> None:
        """Set this segment to the current player frame time."""
        provider = self.time_provider
        seconds = provider() if callable(provider) else None
        if seconds is None:
            return
        widget.setTime(QTime(0, 0, 0).addMSecs(int(round(float(seconds) * 1000))))

    def _update_range_buttons(self) -> None:
        # Do not offer removal of the only segment; the zone would have none.
        only_one = len(self._range_rows) <= 1
        for entry in self._range_rows:
            entry["remove"].setVisible(not only_one)

    def _on_add_range(self) -> None:
        last_end = self._range_rows[-1]["end"].time() if self._range_rows else None
        start = last_end.addSecs(60) if last_end is not None else _to_qtime("00:00:00")
        self._add_range_row(_qtime_string(start), "")
        self._update_range_buttons()
        self._on_times()

    def _remove_range(self, widget) -> None:
        self._range_rows = [e for e in self._range_rows if e["widget"] is not widget]
        widget.setParent(None)
        widget.deleteLater()
        self._update_range_buttons()
        self._on_times()

    def refresh_rect(self) -> None:
        """Update only the rectangle while dragging on the canvas."""
        self._loading = True
        try:
            for key in ("x", "y", "w", "h"):
                val = getattr(self.zone, key)
                spin = self._spins[key]
                if spin.value() != val:
                    spin.setValue(val)
        finally:
            self._loading = False

    def set_selected(self, selected: bool) -> None:
        self.setObjectName("CardSelected" if selected else "Card")
        # Qt reevaluates the stylesheet only when the widget is repainted.
        self.style().unpolish(self)
        self.style().polish(self)

    # ── Widgets → model ──────────────────────────────────────────────────────
    def _on_name(self, text: str) -> None:
        if self._loading:
            return
        # rename() updates the style name while it remains automatic.
        self.zone.rename(text)
        self._refresh_style_label()
        self.changed.emit(self.zone.id)

    def _refresh_style_label(self) -> None:
        s = self.zone.style
        align = ALIGNMENTS.get(s.alignment, "")
        align_txt = tr(align) if align else ""
        suffix = "" if self.zone.style_auto else tr("  (custom)")
        self._style_lbl.setText(
            trf(
                "Style: <b>{}</b> · {} {} · {}{}",
                s.ass_name(),
                s.font,
                s.size,
                align_txt,
                suffix,
            )
        )

    def _on_rect(self, _value: int) -> None:
        if self._loading:
            return
        for key in ("x", "y", "w", "h"):
            setattr(self.zone, key, self._spins[key].value())
        self.changed.emit(self.zone.id)

    def _on_enabled(self, checked: bool) -> None:
        if self._loading:
            return
        self.zone.enabled = checked
        self.changed.emit(self.zone.id)

    def _on_global_time(self, checked: bool) -> None:
        if self._loading:
            return
        self.zone.use_global_time = checked
        self._times_row.setVisible(not checked)
        self.changed.emit(self.zone.id)

    def _on_times(self, _t: QTime | None = None) -> None:
        if self._loading:
            return
        pairs = [(_qtime_string(e["start"].time()),
                  _qtime_string(e["end"].time()))
                 for e in self._range_rows]
        # An end time of 00:00:00 means the end of the video, not an empty range.
        pairs = [(a, "" if b == "00:00:00" else b) for a, b in pairs]
        # Save the entered values without normalization. Ordering and overlaps are
        # resolved when reading them for extraction, not while typing.
        self.zone.set_ranges(pairs, normalize=False)
        self.changed.emit(self.zone.id)

    def _emit_style(self) -> None:
        self.style_requested.emit(self.zone.id)

    def _emit_duplicate(self) -> None:
        self.duplicate_requested.emit(self.zone.id)

    def _emit_delete(self) -> None:
        self.delete_requested.emit(self.zone.id)

    def mousePressEvent(self, ev) -> None:
        self.selected.emit(self.zone.id)
        super().mousePressEvent(ev)


class ZonePanel(QWidget):
    """List of zone cards for the active preset."""

    time_provider = None               # See ZoneCard.time_provider.
    zone_changed = Signal(str)
    zone_selected = Signal(str)
    zone_delete_requested = Signal(str)
    zone_duplicate_requested = Signal(str)
    zone_style_requested = Signal(str)
    sign_style_requested = Signal()
    signs_changed = Signal()
    add_requested = Signal()
    auto_detect_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cards: dict[str, ZoneCard] = {}
        self._preset: Preset | None = None
        self._selected = ""
        self._signs_loading = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel(tr("ZONES"))
        title.setObjectName("Heading")
        head.addWidget(title)
        self._count = QLabel("")
        self._count.setObjectName("Hint")
        head.addWidget(self._count)
        head.addStretch()
        self._auto_btn = QPushButton(tr("Auto-detect"))
        self._auto_btn.setToolTip(tr("Automatically locate the dialogue subtitle area (1–3 s)"))
        self._auto_btn.clicked.connect(self.auto_detect_requested.emit)
        head.addWidget(self._auto_btn)
        self._add_btn = QPushButton(tr("+ Add zone"))
        self._add_btn.setToolTip(tr("Drag over the frame to draw the new zone"))
        self._add_btn.setCheckable(True)
        self._add_btn.clicked.connect(self._on_add)
        head.addWidget(self._add_btn)
        root.addLayout(head)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        # Cards fit the panel width; horizontal scrolling should never appear.
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self._list = QVBoxLayout(inner)
        self._list.setContentsMargins(0, 0, 6, 0)
        self._list.setSpacing(8)

        self._empty = QLabel(
            tr(
                "No zones yet.\n\nClick \"+ Add zone\" and drag over the frame to mark where "
                "subtitles appear."
            )
        )
        self._empty.setObjectName("Hint")
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._list.addWidget(self._empty)
        self._list.addStretch()

        self._scroll.setWidget(inner)
        root.addWidget(self._scroll, 1)

        # Episode signs: per-episode activation and time range, plus preset style.
        self._signs_box = QGroupBox(tr("Signs"))
        self._signs_box.setToolTip(tr("Local sign detection for this episode."))
        s_lay = QVBoxLayout(self._signs_box)
        s_lay.setContentsMargins(8, 6, 8, 6)
        s_lay.setSpacing(6)

        self._signs_enabled = QCheckBox(tr("Look for signs in this episode"))
        self._signs_enabled.setAccessibleName(tr("Look for signs in this episode"))
        self._signs_enabled.setToolTip(
            tr(
                "Enable or disable local sign detection for this episode/session only, "
                "without changing global presets."
            )
        )
        self._signs_enabled.toggled.connect(self._on_signs_changed)
        s_lay.addWidget(self._signs_enabled)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_lbl = QLabel(tr("Time:"))
        mode_lbl.setObjectName("Hint")
        mode_row.addWidget(mode_lbl)
        self._signs_time_mode = QComboBox()
        self._signs_time_mode.setAccessibleName(tr("Sign time mode"))
        self._signs_time_mode.addItem(tr("Match global time"), "global")
        self._signs_time_mode.addItem(tr("Custom"), "custom")
        self._signs_time_mode.setToolTip(
            tr(
                "Use the episode range (global time) or set a custom start and end time for signs."
            )
        )
        self._signs_time_mode.currentIndexChanged.connect(self._on_signs_changed)
        mode_row.addWidget(self._signs_time_mode, 1)
        s_lay.addLayout(mode_row)

        self._signs_times_row = QWidget()
        st_lay = QHBoxLayout(self._signs_times_row)
        st_lay.setContentsMargins(0, 0, 0, 0)
        st_lay.setSpacing(4)
        self._signs_start = QTimeEdit()
        self._signs_end = QTimeEdit()
        self._signs_start_here = QPushButton("◉")
        self._signs_end_here = QPushButton("◉")
        for lbl_txt, widget, here_btn in (
            (tr("Start"), self._signs_start, self._signs_start_here),
            (tr("End"), self._signs_end, self._signs_end_here),
        ):
            lbl = QLabel(lbl_txt)
            lbl.setObjectName("Hint")
            widget.setDisplayFormat("HH:mm:ss.zzz")
            widget.setMinimumWidth(0)
            widget.setStyleSheet(NO_ARROWS)
            widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            widget.timeChanged.connect(self._on_signs_changed)
            here_btn.setObjectName("Icon")
            here_btn.setFixedWidth(26)
            here_btn.setToolTip(trf("{} of signs at the frame you are viewing", lbl_txt))
            here_btn.clicked.connect(lambda _c=False, w=widget: self._mark_sign_here(w))
            st_lay.addWidget(lbl)
            st_lay.addWidget(widget, 1)
            st_lay.addWidget(here_btn)
        s_lay.addWidget(self._signs_times_row)

        style_row = QHBoxLayout()
        self._sign_lbl = QLabel("")
        self._sign_lbl.setObjectName("Hint")
        style_row.addWidget(self._sign_lbl, 1)
        self._sign_btn = QPushButton(tr("Sign style…"))
        self._sign_btn.setToolTip(
            tr("Font, colors and outline of signs in the .ass file (also from the Aegisub catalog)")
        )
        self._sign_btn.clicked.connect(self.sign_style_requested)
        style_row.addWidget(self._sign_btn)
        s_lay.addLayout(style_row)
        root.addWidget(self._signs_box)
        self._refresh_signs_visibility()

    # ── Population ───────────────────────────────────────────────────────────
    def set_signs_state(self, signs_cfg: dict | None) -> None:
        s = signs_cfg or {}
        mode = str(s.get("time_mode") or "global").strip().lower()
        if mode not in ("global", "custom"):
            mode = "global"
        self._signs_loading = True
        try:
            self._signs_enabled.setChecked(bool(s.get("enabled", False)))
            idx = self._signs_time_mode.findData(mode)
            self._signs_time_mode.setCurrentIndex(max(0, idx))
            self._signs_start.setTime(_to_qtime(str(s.get("time_start") or "00:00:00")))
            self._signs_end.setTime(_to_qtime(str(s.get("time_end") or "00:00:00")))
            self._refresh_signs_visibility()
        finally:
            self._signs_loading = False

    def signs_state(self) -> dict:
        mode = str(self._signs_time_mode.currentData() or "global")
        start = _qtime_string(self._signs_start.time())
        end = _qtime_string(self._signs_end.time())
        if mode == "global" and start == "00:00:00":
            start = ""
        return {
            "enabled": bool(self._signs_enabled.isChecked()),
            "time_mode": mode,
            "time_start": start,
            "time_end": "" if end == "00:00:00" else end,
        }

    def _refresh_signs_visibility(self) -> None:
        enabled = self._signs_enabled.isChecked()
        custom = (self._signs_time_mode.currentData() == "custom")
        self._signs_time_mode.setEnabled(enabled)
        self._signs_times_row.setVisible(custom)
        self._signs_times_row.setEnabled(enabled)

    def _on_signs_changed(self, *_args) -> None:
        self._refresh_signs_visibility()
        if not self._signs_loading:
            self.signs_changed.emit()

    def _mark_sign_here(self, widget: QTimeEdit) -> None:
        provider = self.time_provider
        seconds = provider() if callable(provider) else None
        if seconds is None:
            return
        widget.setTime(QTime(0, 0, 0).addMSecs(int(round(float(seconds) * 1000))))

    def set_preset(self, preset: Preset | None) -> None:
        self._preset = preset
        self._rebuild()
        self.refresh_sign_style()

    def refresh_sign_style(self) -> None:
        style = getattr(self._preset, "sign_style", None)
        self._sign_btn.setEnabled(self._preset is not None)
        self._sign_lbl.setText(
            trf("Signs: {} · {} {}", style.ass_name(), style.font, f"{style.size:g}")
            if style
            else ""
        )

    def _rebuild(self) -> None:
        self.setUpdatesEnabled(False)
        try:
            for card in self._cards.values():
                self._list.removeWidget(card)
                card.hide()
                card.setParent(None)
                card.deleteLater()
            self._cards.clear()

            zones = self._preset.zones if self._preset else []
            self._empty.setVisible(not zones)
            self._count.setText(f"({len(zones)})" if zones else "")

            for i, zone in enumerate(zones):
                card = ZoneCard(zone)
                card.time_provider = self.time_provider
                card.changed.connect(self.zone_changed)
                card.selected.connect(self.zone_selected)
                card.delete_requested.connect(self.zone_delete_requested)
                card.duplicate_requested.connect(self.zone_duplicate_requested)
                card.style_requested.connect(self.zone_style_requested)
                # Insert before the final stretch, in preset order.
                self._list.insertWidget(i + 1, card)
                self._cards[zone.id] = card

            self.set_selected(self._selected)
        finally:
            self.setUpdatesEnabled(True)

    def refresh_zone(self, zone_id: str, only_rect: bool = False) -> None:
        card = self._cards.get(zone_id)
        if card is None:
            return
        card.refresh_rect() if only_rect else card.refresh()

    def refresh_all(self) -> None:
        for card in self._cards.values():
            card.refresh()

    def set_selected(self, zone_id: str) -> None:
        self._selected = zone_id or ""
        for zid, card in self._cards.items():
            card.set_selected(zid == self._selected)

    def set_add_active(self, active: bool) -> None:
        self._add_btn.setChecked(active)

    def set_enabled_actions(self, enabled: bool) -> None:
        self._auto_btn.setEnabled(enabled)
        self._add_btn.setEnabled(enabled)
        for card in self._cards.values():
            card.setEnabled(enabled)
        self._signs_box.setEnabled(enabled)

    def _on_add(self) -> None:
        self.add_requested.emit()


def _to_qtime(text: str) -> QTime:
    t = QTime.fromString(text or "00:00:00", "HH:mm:ss.zzz" if "." in (text or "") else "HH:mm:ss")
    return t if t.isValid() else QTime(0, 0, 0)


def _qtime_string(value):
    return value.toString("HH:mm:ss.zzz" if value.msec() else "HH:mm:ss")
