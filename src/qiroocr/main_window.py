"""Main window for video preview, presets, zones, extraction, and results."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QTime, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyleOptionSlider,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from qiroocr import APP_NAME, __version__, crashlog
from qiroocr.config import AppConfig
from qiroocr.frame_view import FrameView
from qiroocr.i18n import tr, trf
from qiroocr.models import Zone, style_name_from
from qiroocr.results_panel import ResultsPanel
from qiroocr.subtitle_overlay import OverlayItem
from qiroocr.theme import ensure_app_stylesheet
from qiroocr.zone_panel import ZonePanel, color_chip

if TYPE_CHECKING:
    from qiroocr.playback import AsyncPreviewReader
    from qiroocr.workers import ExtractWorker

_VIDEO_FILTER = "Video (*.mp4 *.mkv *.avi *.mov *.m4v *.ts *.webm);;All (*)"


def __getattr__(name: str):
    """Lazily expose heavy decoder symbols on module access for startup speed."""
    if name == "AvCapture":
        from qiroocr.extraction.timeline import AvCapture

        globals()["AvCapture"] = AvCapture
        return AvCapture
    if name == "cv2":
        import cv2 as _cv2

        globals()["cv2"] = _cv2
        return _cv2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class SeekSlider(QSlider):
    """Timeline slider that jumps directly to the clicked frame and supports dragging.

    Standard QSlider groove clicks advance by one page step, which causes offset drift
    across long videos. This maps cursor x directly to the exact frame value on press,
    move, and release without delegating to Qt's groove page-stepping.
    """

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setSliderDown(True)
            self.setValue(self._value_at(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.isEnabled() and (
            self.isSliderDown() or (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            self.setValue(self._value_at(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setValue(self._value_at(event.position().x()))
            self.setSliderDown(False)
            self.sliderReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _value_at(self, x: float) -> int:
        """Convert pixel position to slider value, accounting for handle width."""
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderGroove,
            self,
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderHandle,
            self,
        )
        span = groove.width() - handle.width()
        pos = int(round(x)) - groove.x() - handle.width() // 2
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), pos, max(1, span)
        )


class MainWindow(QMainWindow):
    # Signals for the tabbed workspace and production queue (workspace.py).
    queue_progress = Signal(int, str)      # percentage, phase
    extraction_ended = Signal(str)         # "ok" | "failed: …" | "cancelled"
    video_changed = Signal(str)            # opened video path
    _preview_ready = Signal(int, object, int, int, bool)

    def __init__(
        self,
        config_path: Path | None = None,
        cfg: AppConfig | None = None,
        parent: QWidget | None = None,
        embedded: bool = False,
        *,
        cfg_path: Path | None = None,
    ) -> None:
        flags = Qt.WindowType.Widget if embedded else Qt.WindowType.Window
        super().__init__(parent, flags)
        # Set by workspace.py: queue mode suppresses modal dialogs on completion,
        # and the gate allows only one tab to use the GPU at a time.
        self.queue_mode = False
        self.extraction_gate = None
        self.setWindowTitle(f"{APP_NAME} v{__version__}")
        ensure_app_stylesheet(self)
        self.resize(1360, 840)
        self.setMinimumSize(1040, 660)

        resolved_path = cfg_path or config_path
        self.cfg = cfg if cfg is not None else AppConfig.load(resolved_path)
        self._video_path: str | None = None
        self._cap = None
        self._preview_reader: AsyncPreviewReader | None = None
        self._fps = 0.0
        self._frames = 0
        self._worker: ExtractWorker | None = None
        self._auto_zone_worker = None
        self._retired: list = []      # Threads retained if teardown timed out.
        self._result = None
        self._last_written: list[Path] = []
        self._bursts_cache: dict | None = None
        self._bursts_for = None
        self._cached_settings_page = None
        self._shared_cfg_mode = False
        self._episode_signs = self._extract_signs_dict(self.cfg.signs)
        self._preview_ready.connect(
            self._on_async_frame_ready, Qt.ConnectionType.QueuedConnection
        )

        # Defer scrubbing refinement slightly while dragging slider.
        self._scrub = QTimer(self)
        self._scrub.setInterval(80)
        self._scrub.setSingleShot(True)
        self._scrub.timeout.connect(self._show_current_frame)

        # Playback advances sequentially using wall clock instead of seeking each tick.
        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._clock = time.perf_counter     # Playback clock; tests may replace it.
        self._play_timer.timeout.connect(self._on_play_tick)

        # Batch config saves to avoid writing disk on every spinbox keystroke.
        self._save_timer = QTimer(self)
        self._save_timer.setInterval(400)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(lambda: self.cfg.save())

        # Batch recoverable session writes, including manual edits.
        self._session = None
        self._session_timer = QTimer(self)
        self._session_timer.setInterval(1500)
        self._session_timer.setSingleShot(True)
        self._session_timer.timeout.connect(self._save_session)

        self._build()
        self.zone_panel.signs_changed.connect(self._on_signs_changed)
        self._sync_signs_ui()
        self._restore_geometry()
        self._reload_presets()
        # Restore subtitle overlay visibility.
        overlay_on = bool(self.cfg.overlay.get("visible", False))
        self.results.set_overlay_checked(overlay_on)
        self.frame_view.set_overlay_visible(overlay_on)
        self._update_actions()

    # ── Construction ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        central = QWidget()
        central.setObjectName("Central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        root.addWidget(self._toolbar())

        # Two views: Prepare (video, range, and zones) and Results (video above full table).
        self._left = self._left_pane()
        self._hsplit = QSplitter(Qt.Orientation.Horizontal)
        self._hsplit.addWidget(self._left)
        inspector = self._right_pane()
        inspector.setMinimumWidth(280)
        self._hsplit.addWidget(inspector)
        self._hsplit.setStretchFactor(0, 5)
        self._hsplit.setStretchFactor(1, 2)
        self._hsplit.setChildrenCollapsible(False)
        self._hsplit.setSizes([900, 340])

        self._splitter = QSplitter(Qt.Orientation.Vertical)
        results = self._results_pane()
        results.setMinimumHeight(140)
        self._splitter.addWidget(results)
        self._splitter.setChildrenCollapsible(False)

        self._views = QStackedWidget()
        self._views.addWidget(self._hsplit)
        self._views.addWidget(self._splitter)
        self._editor = None
        self._editor_dirty = False
        root.addWidget(self._views, 1)

        root.addWidget(self._bottom_bar())
        self._install_shortcuts()
        device = str(self.cfg.globals.get("device") or "")
        if device:
            self._device_lbl.setText(device)
        elif self.cfg.globals.get("use_gpu"):
            self._device_lbl.setText("gpu")

    def _ensure_editor(self):
        if self._editor is None:
            from qiroocr.editor import SubtitleEditor

            self._editor = SubtitleEditor(self)
            self._editor.changed.connect(self._on_editor_changed)
            self._editor.closed.connect(lambda: self._set_view("prep"))
            self._editor.open_subtitle_requested.connect(self._open_subtitle_menu)
            self._views.addWidget(self._editor)
        return self._editor

    def _toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("Toolbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(6)

        self._open_btn = QPushButton(tr("Open video"))
        self._open_btn.setToolTip("Ctrl+O")
        self._open_btn.setAccessibleName(tr("Open video"))
        self._open_btn.clicked.connect(self._open_video)
        lay.addWidget(self._open_btn)

        self._video_lbl = QLabel(tr("No video loaded"))
        self._video_lbl.setObjectName("Hint")
        lay.addWidget(self._video_lbl, 1)

        self._view_prep = QPushButton(tr("Prepare"))
        self._view_results = QPushButton(tr("Results"))
        self._view_editor = QPushButton(tr("Editor"))
        for btn, mode, tip in (
            (self._view_prep, "prep", tr("Video, range and zones  (F2)")),
            (
                self._view_results,
                "results",
                tr("Results table with suggestions and cleanup  (F3)"),
            ),
            (
                self._view_editor,
                "editor",
                tr("Aegisub-style editor: timing, split, join…  (F4)"),
            ),
        ):
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, m=mode: self._set_view(m))
            lay.addWidget(btn)
        self._view_prep.setChecked(True)
        self._view_results.setEnabled(False)
        self._view_editor.setEnabled(False)

        self._summary_btn = QPushButton(tr("Summary"))
        self._summary_btn.setToolTip(
            tr("Show the last extraction summary: lines and time for each phase")
        )
        self._summary_btn.clicked.connect(self._show_summary)
        self._summary_btn.setEnabled(False)
        lay.addWidget(self._summary_btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #2f2f35;")
        lay.addWidget(sep)

        lbl = QLabel(tr("Preset:"))
        lay.addWidget(lbl)
        self._preset_combo = QComboBox()
        self._preset_combo.setMinimumWidth(190)
        self._preset_combo.setToolTip(
            tr("One preset per series, with its zones and styles")
        )
        self._preset_combo.setAccessibleName(tr("Preset selector"))
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        lay.addWidget(self._preset_combo)

        self._preset_btn = QPushButton(tr("Manage…"))
        self._preset_btn.setAccessibleName(tr("Manage presets"))
        self._preset_btn.clicked.connect(self._manage_presets)
        lay.addWidget(self._preset_btn)

        self._settings_btn = QPushButton(tr("Settings"))
        self._settings_btn.setAccessibleName(tr("Open settings"))
        self._settings_btn.clicked.connect(self._open_settings)
        lay.addWidget(self._settings_btn)
        return bar

    def _left_pane(self) -> QWidget:
        pane = QWidget()
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.frame_view = FrameView()
        self.frame_view.zone_created.connect(self._on_zone_created)
        self.frame_view.zone_changed.connect(self._on_zone_dragged)
        self.frame_view.zone_edited.connect(self._on_zone_edited)
        self.frame_view.zone_selected.connect(self._on_zone_selected_canvas)
        self.frame_view.zone_delete_requested.connect(self._delete_zone)
        self.frame_view.add_mode_finished.connect(
            lambda: self.zone_panel.set_add_active(False)
        )
        self.frame_view.overlay_moved.connect(self._on_overlay_moved)
        self.frame_view.overlay_scaled.connect(self._on_overlay_scaled)
        self.frame_view.overlay_released.connect(self._on_overlay_released)
        lay.addWidget(self.frame_view, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._time_lbl = QLabel("--:--:--")
        self._time_lbl.setObjectName("Mono")
        self._time_lbl.setMinimumWidth(76)
        self._slider = SeekSlider(Qt.Orientation.Horizontal)
        self._slider.setEnabled(False)
        self._slider.setAccessibleName(tr("Video timeline"))
        self._slider.valueChanged.connect(self._on_slider)
        self._slider.sliderReleased.connect(self._on_slider_released)
        self._dur_lbl = QLabel("--:--:--")
        self._dur_lbl.setObjectName("Mono")
        self._dur_lbl.setMinimumWidth(76)
        self._dur_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self._time_lbl)
        row.addWidget(self._slider, 1)
        row.addWidget(self._dur_lbl)
        lay.addLayout(row)
        lay.addLayout(self._transport())
        self._nav_widgets = []
        return pane

    def _range_box(self) -> QWidget:
        """Episode range (global zone time range) with in/out markers."""
        box = QGroupBox(tr("Episode range"))
        box.setToolTip(
            tr(
                "Video segment processed in zones using the global time range.\n"
                "End 00:00:00 = until the end."
            )
        )
        grid = QGridLayout(box)
        grid.setContentsMargins(8, 6, 8, 6)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        self._start_time = QTimeEdit()
        self._end_time = QTimeEdit()
        self._here_start = QPushButton(tr("Mark start  (I)"))
        self._here_end = QPushButton(tr("Mark end  (O)"))
        for row, (label, widget, button, tip) in enumerate(
            (
                (
                    tr("Start"),
                    self._start_time,
                    self._here_start,
                    tr("Sets the start to the current frame"),
                ),
                (
                    tr("End"),
                    self._end_time,
                    self._here_end,
                    tr("Sets the end to the current frame"),
                ),
            )
        ):
            widget.setDisplayFormat("HH:mm:ss.zzz")
            widget.timeChanged.connect(self._on_global_time)
            button.setToolTip(tip)
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(widget, row, 1)
            grid.addWidget(button, row, 2)
        self._here_start.clicked.connect(lambda: self._set_time_here(self._start_time))
        self._here_end.clicked.connect(lambda: self._set_time_here(self._end_time))
        hint = QLabel(
            tr("I / O mark the current frame · Shift+I / Shift+O jump to that point")
        )
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        grid.addWidget(hint, 2, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        return box

    def _goto_time(self, widget: QTimeEdit) -> None:
        """Jump to the start or end of the range (Shift+I / Shift+O)."""
        if not self._fps or not self._cap:
            return
        t = widget.time()
        seconds = t.hour() * 3600 + t.minute() * 60 + t.second() + t.msec() / 1000
        if seconds <= 0 and widget is self._end_time:
            return
        self._seek_frame(int(round(seconds * self._fps)))

    def _transport(self) -> QHBoxLayout:
        """Video navigation controls with player-style behavior."""
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addStretch()

        self._nav_btns: dict[str, QPushButton] = {}
        for key, text, tip, slot in (
            ("prev_sub", "⇤", tr("Previous subtitle  (Ctrl+←)"), lambda: self._jump_sub(-1)),
            ("back10", "«", tr("10 s back  (Shift+←)"), lambda: self._nudge(-10.0)),
            ("prev_f", "◀", tr("Previous frame  (←)"), lambda: self._step(-1)),
            ("play", "▶", tr("Play / pause  (Space)"), self._toggle_play),
            ("next_f", "▶", tr("Next frame  (→)"), lambda: self._step(1)),
            ("fwd10", "»", tr("10 s forward  (Shift+→)"), lambda: self._nudge(10.0)),
            ("next_sub", "⇥", tr("Next subtitle  (Ctrl+→)"), lambda: self._jump_sub(1)),
        ):
            btn = QPushButton(text)
            btn.setObjectName("Primary" if key == "play" else "Icon")
            btn.setToolTip(tip)
            btn.setFixedWidth(46 if key == "play" else 34)
            btn.clicked.connect(slot)
            btn.setEnabled(False)
            row.addWidget(btn)
            self._nav_btns[key] = btn
        self._nav_btns["prev_f"].setText("◀|")
        self._nav_btns["next_f"].setText("|▶")

        row.addStretch()
        self._frame_lbl = QLabel("")
        self._frame_lbl.setObjectName("Hint")
        self._frame_lbl.setMinimumWidth(110)
        self._frame_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self._frame_lbl)
        return row

    def _right_pane(self) -> QWidget:
        """Zone inspector anchored to the right of the video."""
        pane = QWidget()
        pane.setObjectName("Inspector")
        lay = QVBoxLayout(pane)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        lay.addWidget(self._range_box())
        self.zone_panel = ZonePanel()
        self.zone_panel.time_provider = self._current_seconds
        self.zone_panel.add_requested.connect(self._start_add_zone)
        self.zone_panel.auto_detect_requested.connect(self._auto_detect_zones)
        self.zone_panel.zone_changed.connect(self._on_zone_panel_changed)
        self.zone_panel.zone_selected.connect(self._on_zone_selected_panel)
        self.zone_panel.zone_delete_requested.connect(self._delete_zone)
        self.zone_panel.zone_duplicate_requested.connect(self._duplicate_zone)
        self.zone_panel.zone_style_requested.connect(self._edit_style)
        self.zone_panel.sign_style_requested.connect(self._edit_sign_style)
        lay.addWidget(self.zone_panel, 1)
        self._right_splitter = pane
        return pane

    def _results_pane(self) -> QWidget:
        self.results = ResultsPanel()
        self.results.seek_requested.connect(self._seek_frame)
        self.results.edited.connect(self._on_results_edited)
        self.results.selection_changed.connect(self._on_result_selected)
        self.results.overlay_toggled.connect(self._toggle_overlay)
        self.results.cleanup_requested.connect(self._run_cleanup)
        self.results.suggestions_requested.connect(self._open_suggestions)
        self.results.lens_retry_requested.connect(self._retry_lens)
        self.results.merge_requested.connect(self._merge_selected)
        return self.results

    def _set_view(self, mode: str) -> None:
        """Switch between ``prep``, ``results``, and ``editor`` views."""
        if mode in ("results", "editor") and not self._view_results.isEnabled():
            mode = "prep"
        if mode == "editor":
            editor = self._ensure_editor()
            editor.load(
                self._result.subs,
                self._result.info.fps or self._fps,
                self._cap,
                getattr(self._result.info, "timeline", None),
            )
            editor.set_subtitle_files(self._existing_subtitle_files())
            self._views.setCurrentWidget(editor)
            editor.setFocus()
        elif mode == "results":
            if self._editor_dirty:
                self._editor_dirty = False
                self._refresh_results()
            self._splitter.insertWidget(0, self._left)
            self._splitter.setStretchFactor(0, 3)
            self._splitter.setStretchFactor(1, 2)
            self._views.setCurrentWidget(self._splitter)
        else:
            self._hsplit.insertWidget(0, self._left)
            self._views.setCurrentWidget(self._hsplit)
        for sc in getattr(self, "_player_shortcuts", []):
            sc.setEnabled(mode != "editor")
        self._view_prep.setChecked(mode == "prep")
        self._view_results.setChecked(mode == "results")
        self._view_editor.setChecked(mode == "editor")

    def _on_editor_changed(self) -> None:
        """Redistribute lines by zone after the editor adds or removes them."""
        if self._result is None or self._editor is None:
            return
        by_zone = self._result.by_zone
        fallback = next(iter(by_zone), "")
        rebuilt: dict = {zone: [] for zone in by_zone}
        for sub in self._editor.subs():
            zone = sub.zone_id if sub.zone_id in rebuilt else fallback
            rebuilt.setdefault(zone, []).append(sub)
        for zone in rebuilt:
            rebuilt[zone].sort(key=lambda x: (x.frame_start, x.frame_end))
        by_zone.clear()
        by_zone.update(rebuilt)
        self._editor_dirty = True
        self._on_results_edited()

    def _bottom_bar(self) -> QWidget:
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFormat("")
        self._progress.setAccessibleName(tr("Extraction progress"))
        lay.addWidget(self._progress, 2)

        self._device_lbl = QLabel("")
        self._device_lbl.setObjectName("Hint")
        self._device_lbl.setMinimumWidth(90)
        self._device_lbl.setToolTip(tr("OCR device reported by extraction."))
        lay.addWidget(self._device_lbl)
        self._speed_lbl = QLabel("")
        self._speed_lbl.setObjectName("Hint")
        lay.addWidget(self._speed_lbl)

        self._status = QLabel(tr("Open a video and define at least one zone."))
        self._status.setObjectName("Status")
        lay.addWidget(self._status, 3)

        self._save_btn = QPushButton(tr("Save files"))
        self._save_btn.setToolTip(
            tr("Rewrite the .ass/.srt file with the corrections made in the table")
        )
        self._save_btn.clicked.connect(self._save_outputs)
        self._save_btn.setEnabled(False)
        lay.addWidget(self._save_btn)

        self._open_sub_btn = QPushButton(tr("Open subtitle"))
        self._open_sub_btn.setToolTip(
            tr("Open generated .ass or .srt with the system default application")
        )
        self._open_sub_btn.clicked.connect(self._open_subtitle_menu)
        self._open_sub_btn.setEnabled(False)
        lay.addWidget(self._open_sub_btn)

        self._extract_btn = QPushButton(tr("Extract"))
        self._extract_btn.setObjectName("Primary")
        self._extract_btn.setToolTip("Ctrl+E")
        self._extract_btn.setAccessibleName(tr("Start subtitle extraction"))
        self._extract_btn.clicked.connect(self._start_extraction)
        lay.addWidget(self._extract_btn)

        self._stop_btn = QPushButton(tr("Stop"))
        self._stop_btn.setObjectName("Danger")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_extraction)
        lay.addWidget(self._stop_btn)
        return bar

    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, self._open_video)
        QShortcut(QKeySequence("Ctrl+E"), self, self._start_extraction)
        QShortcut(QKeySequence("Ctrl+S"), self, self._save_outputs)
        QShortcut(QKeySequence("Escape"), self, self._on_escape)
        QShortcut(QKeySequence("F2"), self, lambda: self._set_view("prep"))
        QShortcut(QKeySequence("F3"), self, lambda: self._set_view("results"))
        QShortcut(QKeySequence("F4"), self, lambda: self._set_view("editor"))
        # Video navigation uses standard player keys; editor shortcuts take over in editor view.
        self._player_shortcuts: list[QShortcut] = []
        for keys, slot in (
            ("Space", self._toggle_play),
            ("Left", lambda: self._step(-1)),
            ("Right", lambda: self._step(1)),
            ("Shift+Left", lambda: self._nudge(-10.0)),
            ("Shift+Right", lambda: self._nudge(10.0)),
            ("Ctrl+Left", lambda: self._jump_sub(-1)),
            ("Ctrl+Right", lambda: self._jump_sub(1)),
            ("I", lambda: self._set_time_here(self._start_time)),
            ("O", lambda: self._set_time_here(self._end_time)),
            ("Shift+I", lambda: self._goto_time(self._start_time)),
            ("Shift+O", lambda: self._goto_time(self._end_time)),
        ):
            self._player_shortcuts.append(
                QShortcut(QKeySequence(keys), self, self._unless_typing(slot, keys))
            )

    @staticmethod
    def _unless_typing(slot, keys: str = ""):
        """Let the focused widget handle keys that belong to it."""
        bare_arrow = keys in ("Left", "Right")

        def guarded() -> None:
            focus = QApplication.focusWidget()
            if isinstance(focus, (QLineEdit, QAbstractSpinBox)):
                return
            if (
                isinstance(focus, QAbstractItemView)
                and focus.state() == QAbstractItemView.State.EditingState
            ):
                return
            if keys == "Space" and isinstance(focus, QAbstractButton):
                return
            if bare_arrow and isinstance(focus, (QAbstractItemView, QComboBox)):
                return
            slot()

        return guarded

    # ── Presets ──────────────────────────────────────────────────────────────
    def _reload_presets(self, select_id: str | None = None) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        for preset in self.cfg.presets:
            icon_zone = preset.zones[0].color if preset.zones else "#8a8a92"
            self._preset_combo.addItem(
                QIcon(color_chip(icon_zone, 10)), preset.name, preset.id
            )
        self._preset_combo.blockSignals(False)

        target = select_id or self.cfg.data.get("active_preset_id")
        index = self._preset_combo.findData(target)
        if index < 0 and self._preset_combo.count():
            index = 0
        if index >= 0:
            self._preset_combo.setCurrentIndex(index)
            self.cfg.set_active_preset(self._preset_combo.currentData())
        self._load_active_preset()

    def _load_active_preset(self) -> None:
        preset = self.cfg.active_preset()
        zones = preset.zones if preset else []
        if any(zone.sync_style_name() for zone in zones):
            self._save_timer.start()
        self.zone_panel.set_preset(preset)
        self.frame_view.set_zones(zones)
        self._update_actions()

    def _on_preset_changed(self, _index: int) -> None:
        preset_id = self._preset_combo.currentData()
        if not preset_id:
            return
        self.cfg.set_active_preset(preset_id)
        self._maybe_scale_preset()
        self.cfg.save()
        self._load_active_preset()

    def _manage_presets(self) -> None:
        from qiroocr.preset_dialog import PresetDialog

        dialog = PresetDialog(self.cfg, self)
        dialog.exec()
        self._reload_presets(dialog.selected_id())

    def _maybe_scale_preset(self) -> None:
        """Offer to rescale a preset made for a different resolution."""
        preset = self.cfg.active_preset()
        if preset is None or not self._video_path or not preset.zones:
            return
        vw, vh = self.frame_view.video_size()
        if not vw or not vh:
            return
        if not preset.video_width or not preset.video_height:
            preset.video_width, preset.video_height = vw, vh
            return
        if (preset.video_width, preset.video_height) == (vw, vh):
            return

        answer = QMessageBox.question(
            self,
            tr("Different resolution"),
            trf(
                '"{}" was saved for {}×{} and this video is {}×{}.\n\n'
                "Rescale zones proportionally?",
                preset.name,
                preset.video_width,
                preset.video_height,
                vw,
                vh,
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            preset.scaled_to(vw, vh)
            self._set_status(trf("Zones rescaled to {}×{}.", vw, vh))

    # ── Video ────────────────────────────────────────────────────────────────
    def _open_video(self) -> None:
        if self._busy():
            return
        start_dir = str(Path(self._video_path).parent) if self._video_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open video"), start_dir, tr(_VIDEO_FILTER)
        )
        if path:
            self._load_video(path, asynchronous=True)

    def _load_video(self, path: str, *, asynchronous: bool = False) -> None:
        if asynchronous:
            if self._busy():
                return
            from qiroocr.workers import VideoLoadWorker

            self._set_playing(False)
            self._scrub.stop()
            self._worker = VideoLoadWorker(path)
            self._worker.progress.connect(self._on_video_progress)
            self._worker.finished_ok.connect(self._on_video_loaded)
            self._worker.failed.connect(self._on_video_failed)
            self._worker.cancelled.connect(self._on_video_cancelled)
            self._set_busy(True)
            self._set_status(tr("Opening video… click Stop to cancel."))
            self._worker.start()
            return
        from qiroocr.extraction.timeline import AvCapture

        cap = AvCapture(path)
        self._adopt_video(path, cap)

    def _on_video_progress(self, message, done, total):
        self._progress.setRange(0, 100 if total else 0)
        if total:
            self._progress.setValue(min(100, max(0, int(done / total * 100))))
        self._set_status(trf("{}… you can cancel with Stop.", message))

    def _on_video_loaded(self, path, cap, preview):
        self._set_busy(False)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        try:
            self._adopt_video(path, cap, preview)
        except Exception as exc:
            cap.release()
            if self._cap is cap:
                self._cap = None
            self._on_video_failed(str(exc))

    def _on_video_failed(self, message):
        self._set_busy(False)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._set_status(tr("Could not open the video."), "StatusError")
        QMessageBox.critical(self, tr("Open video"), message)

    def _on_video_cancelled(self):
        self._set_busy(False)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._set_status(tr("Video loading canceled."), "StatusWarn")

    def _adopt_video(self, path, cap, preview=None):
        import cv2
        from qiroocr.playback import AsyncPreviewReader

        if not cap.isOpened():
            QMessageBox.critical(
                self, tr("Open video"), trf("Could not open:\n{}", path)
            )
            return
        if self._preview_reader is not None:
            self._preview_reader.close()
            self._preview_reader = None
        if self._cap is not None:
            self._cap.release()

        self._cap = cap
        self._video_path = path
        self._last_written = []
        self._preview_reader = AsyncPreviewReader(
            path,
            on_frame=lambda idx, bgr, vw, vh, exact: self._preview_ready.emit(
                idx, bgr, vw, vh, exact
            ),
            max_size=(1920, 1080),
            hwaccel=str(self.cfg.playback.get("hwaccel", "auto") or "auto"),
            cache_frames=96,
            prefetch_frames=24,
        )
        self.video_changed.emit(path)
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        self._frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._video_lbl.setText(
            f"{Path(path).name}   ·   {width}×{height}   ·   {self._fps:.3f} fps"
        )
        duration = cap.timeline.final
        self._dur_lbl.setText(_hms(duration))

        self._slider.blockSignals(True)
        self._slider.setEnabled(self._frames > 1)
        self._slider.setRange(0, max(0, self._frames - 1))
        self._slider.setValue(min(self._frames // 3, max(0, self._frames - 1)))
        self._slider.blockSignals(False)

        self._start_time.blockSignals(True)
        self._end_time.blockSignals(True)
        self._start_time.setTime(_to_qtime(self.cfg.globals.get("time_start", "00:00:00")))
        self._end_time.setTime(_seconds_to_qtime(duration))
        self._start_time.blockSignals(False)
        self._end_time.blockSignals(False)
        self.cfg.globals["time_end"] = _qtime_string(self._end_time.time())

        for btn in self._nav_btns.values():
            btn.setEnabled(self._frames > 1)
        self._update_time_labels()

        if preview is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._slider.value())
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self.frame_view.set_frame(frame)
            self._refresh_overlay_for_frame()
        else:
            self.frame_view.set_frame(preview)
        self._maybe_scale_preset()
        self._load_active_preset()
        self.cfg.save()
        self.results.clear()
        self._result = None
        self._session = None
        self._save_btn.setEnabled(False)
        self._update_open_sub_button()
        self._set_status(trf("Video loaded: {} frames.", self._frames))
        self._offer_session()

    def _on_slider(self, value: int) -> None:
        self._update_time_labels()
        dragging = self._slider.isSliderDown()
        if self.frame_view.overlay_visible():
            self._refresh_overlay_for_frame(defer_hint=dragging)
        reader = self._preview_reader
        if reader is not None:
            if dragging:
                hit = reader.get_scrub_cached(value)
                if hit is not None:
                    bgr, vw, vh, exact = hit
                    self.frame_view.set_fast_preview(not exact)
                    self.frame_view.set_frame(bgr, (vw, vh))
                    if not exact:
                        self._scrub.start()
                    return
                self.frame_view.set_fast_preview(True)
                reader.request(value, exact=False)
                self._scrub.start()
                return
            hit_exact = reader.get_cached(value, allow_draft=False)
            if hit_exact is not None:
                self._scrub.stop()
                self.frame_view.set_fast_preview(False)
                self.frame_view.set_frame(hit_exact[0], (hit_exact[1], hit_exact[2]))
                return
            self.frame_view.set_fast_preview(False)
            reader.request(value, exact=True)
            return
        self._scrub.start()

    def _on_slider_released(self) -> None:
        self._scrub.stop()
        self._show_current_frame()

    @crashlog.guard
    def _on_async_frame_ready(
        self, frame_idx: int, bgr, vw: int, vh: int, exact: bool
    ) -> None:
        if self._cap is None:
            return
        cur = self._slider.value()
        if exact:
            if frame_idx != cur and not (
                self._play_timer.isActive() and abs(frame_idx - cur) <= 2
            ):
                return
            self.frame_view.set_fast_preview(False)
        else:
            if not self._slider.isSliderDown():
                return
            reader = self._preview_reader
            if reader is not None and reader.latest_request()[0] != cur:
                return
            if frame_idx != cur:
                return
            self.frame_view.set_fast_preview(True)
        self.frame_view.set_frame(bgr, (vw, vh))

    @crashlog.guard
    def _show_current_frame(self) -> None:
        if self._cap is None:
            return
        import cv2

        frame_idx = self._slider.value()
        reader = self._preview_reader
        if reader is not None:
            hit = reader.get_cached(frame_idx, allow_draft=False)
            if hit is not None:
                self.frame_view.set_fast_preview(False)
                self.frame_view.set_frame(hit[0], (hit[1], hit[2]))
                self._refresh_overlay_for_frame()
                return
            if reader._open_error is None:
                reader.request(frame_idx, exact=True)
                self._refresh_overlay_for_frame()
                return
        self.frame_view.set_fast_preview(False)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self.frame_view.set_frame(frame)
        self._refresh_overlay_for_frame()

    # ── Playback and navigation ──────────────────────────────────────────────
    def _toggle_play(self) -> None:
        self._set_playing(not self._play_timer.isActive())

    def _set_playing(self, playing: bool) -> None:
        if playing and (self._cap is None or self._frames <= 1):
            return
        if playing:
            import cv2

            next_idx = min(self._slider.value() + 1, self._frames - 1)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, next_idx)
            if self._preview_reader is not None:
                self._preview_reader.set_playing(True, next_idx)
            self.frame_view.set_fast_preview(False)
            self._play_t0 = self._clock()
            self._play_s0 = self._cap.timeline.seconds(self._slider.value())
            interval = int(500 / self._fps) if self._fps else 20
            self._play_timer.start(max(4, interval))
            self._nav_btns["play"].setText("⏸")
        else:
            self._play_timer.stop()
            if self._preview_reader is not None:
                self._preview_reader.set_playing(False, self._slider.value())
            self.frame_view.set_fast_preview(False)
            self._nav_btns["play"].setText("▶")

    @crashlog.guard
    def _on_play_tick(self) -> None:
        if self._cap is None:
            self._set_playing(False)
            return
        timeline = self._cap.timeline
        current = self._slider.value()
        elapsed = self._clock() - self._play_t0
        target = min(
            self._slider.maximum(),
            max(0, timeline.index(self._play_s0 + elapsed + 1e-6) - 1),
        )
        if target <= current:
            return
        behind = target - current
        if behind > 1.5 * (self._fps or 25):
            self._play_t0, self._play_s0 = self._clock(), timeline.seconds(current)
            target = current + 1
            behind = 1
        reader = self._preview_reader
        hit = reader.get_cached(target, allow_draft=False) if reader is not None else None
        if hit is not None:
            reader.update_play_cursor(target)
            value = target
            self._slider.blockSignals(True)
            self._slider.setValue(value)
            self._slider.blockSignals(False)
            self._update_time_labels()
            self.frame_view.set_frame(hit[0], (hit[1], hit[2]))
            self._refresh_overlay_for_frame()
            if value >= self._slider.maximum():
                self._set_playing(False)
            return
        for _ in range(behind - 1):
            if not self._cap.grab():
                break
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._set_playing(False)
            return
        if reader is not None:
            if behind > 8:
                reader.set_playing(True, target)
            else:
                reader.update_play_cursor(target)
        value = target
        self._slider.blockSignals(True)
        self._slider.setValue(value)
        self._slider.blockSignals(False)
        self._update_time_labels()
        self.frame_view.set_frame(frame)
        self._refresh_overlay_for_frame()
        if value >= self._slider.maximum():
            self._set_playing(False)

    def _step(self, delta: int) -> None:
        self._set_playing(False)
        self._seek_frame(self._slider.value() + delta)

    def _nudge(self, seconds: float) -> None:
        self._set_playing(False)
        target = (
            self._cap.timeline.index(
                self._cap.timeline.seconds(self._slider.value()) + seconds
            )
            if self._cap is not None
            else self._slider.value()
        )
        self._seek_frame(target)

    def _jump_sub(self, direction: int) -> None:
        """Move to the start of the previous or next subtitle."""
        if self._result is None:
            return
        self._set_playing(False)
        current = self._slider.value()
        live = [s for s in self._result.subs if not s.deleted]
        if direction > 0:
            candidates = [s for s in live if s.frame_start > current]
            target = min(candidates, key=lambda s: s.frame_start, default=None)
        else:
            candidates = [s for s in live if s.frame_start < current]
            target = max(candidates, key=lambda s: s.frame_start, default=None)
        if target is None:
            self._set_status(tr("No more subtitles in that direction."))
            return
        self._seek_frame(target.frame_start)
        self.results.select_sub(target)

    def _update_time_labels(self) -> None:
        if self._fps:
            self._time_lbl.setText(
                _hms(self._cap.timeline.seconds(self._slider.value()))
            )
        self._frame_lbl.setText(
            f"frame {self._slider.value()} / {max(0, self._frames - 1)}"
        )

    def _seek_frame(self, frame: int) -> None:
        if self._cap is None:
            return
        self._slider.setValue(max(0, min(frame, self._slider.maximum())))
        self._show_current_frame()

    def _on_results_edited(self) -> None:
        """Mark the table for re-export after a text or reading change."""
        if self._result is None:
            return
        self._save_btn.setEnabled(True)
        self._set_status(
            tr('Unsaved changes — click "Save files" (Ctrl+S).'), "StatusWarn"
        )
        self._session_timer.start()

    # ── Recoverable session ──────────────────────────────────────────────────
    def _offer_session(self) -> None:
        """Offer to restore a saved session when opening a video."""
        if not self._video_path or not self.cfg.output.get("autosave_session", True):
            return
        preset = self.cfg.active_preset()
        from qiroocr import session as sess

        found = sess.find_for(self._video_path, preset.id if preset else "")
        if found is None or not found.total_subs():
            return

        box = QMessageBox(self)
        box.setWindowTitle(tr("Session saved"))
        box.setIcon(QMessageBox.Icon.Question)
        if found.can_resume():
            box.setText(
                trf(
                    "This video has an unfinished extraction:\n\n"
                    "  {} lines · {} % of OCR\n"
                    "  saved on {}\n\nWhat would you like to do?",
                    found.total_subs(),
                    found.progress_pct(),
                    _when(found.saved_at),
                )
            )
            resume = box.addButton(
                tr("Resume from there"), QMessageBox.ButtonRole.AcceptRole
            )
            recover = box.addButton(
                tr("Restore extracted results only"), QMessageBox.ButtonRole.ActionRole
            )
            box.addButton(tr("Start from scratch"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(resume)
        else:
            box.setText(
                trf(
                    "This video has saved results:\n\n"
                    "  {} lines · {}\n"
                    "  saved on {}\n\nRestore them?",
                    found.total_subs(),
                    found.phase_label(),
                    _when(found.saved_at),
                )
            )
            resume = None
            recover = box.addButton(tr("Recover"), QMessageBox.ButtonRole.AcceptRole)
            box.addButton(tr("Ignore"), QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(recover)
        box.exec()

        clicked = box.clickedButton()
        if clicked is recover:
            self._restore_session(found)
        elif resume is not None and clicked is resume:
            self._restore_session(found)
            self._session = found          # The next extraction resumes here.
            self._set_status(
                trf(
                    'Restored {} lines. Click "Extract" to resume from {} %.',
                    found.total_subs(),
                    found.progress_pct(),
                ),
                "StatusWarn",
            )

    def _restore_session(self, found) -> None:
        from qiroocr.extraction.runner import result_from_session

        self._result = result_from_session(found, self.cfg)
        self._session = found
        self._refresh_results()
        self._save_btn.setEnabled(True)
        self._view_results.setEnabled(True)
        self._view_editor.setEnabled(True)
        self._update_open_sub_button()
        if not found.can_resume():
            self._set_view("editor")
            self._set_status(
                trf(
                    "Session restored: {} lines ({}).",
                    found.total_subs(),
                    found.phase_label(),
                ),
                "StatusOk",
            )

    def _save_session(self) -> None:
        """Save the current table state, including corrections."""
        if self._result is None or not self._video_path:
            return
        if not self.cfg.output.get("autosave_session", True):
            return
        from qiroocr import session as sess

        preset = self.cfg.active_preset()
        if self._session is None:
            self._session = sess.Session(phase=sess.PHASE_DONE)
        s = self._session
        s.video_path = self._video_path
        if preset is not None:
            s.preset_id, s.preset_name, s.preset = (
                preset.id,
                preset.name,
                preset.to_dict(),
            )
        info = self._result.info
        s.fps, s.width, s.height = info.fps, info.width, info.height
        s.num_frames = info.num_frames
        s.by_zone = self._result.by_zone
        s.reports = list(self._result.reports)
        s.elapsed = self._result.elapsed
        s.lens_note = self._result.lens_note
        if s.is_finished():
            s.last_frame = -1
        if s.path is None:
            s.path = sess.path_for(self._video_path, s.preset_id)
        s.save()

    # ── Subtitle overlay ─────────────────────────────────────────────────────
    def _toggle_overlay(self, on: bool) -> None:
        self.cfg.overlay["visible"] = bool(on)
        self._save_timer.start()
        self.frame_view.set_overlay_visible(on)
        if on:
            self._refresh_overlay_for_frame()

    @crashlog.guard
    def _on_result_selected(self, sub) -> None:
        if self.frame_view.overlay_visible() and self._cap is None:
            self._refresh_overlay(sub)

    def _subs_at_frame(self, frame: int) -> list:
        """Lines visible in the frame, at most one per zone."""
        if self._result is None:
            return []
        active = [
            s
            for s in self._result.subs
            if not s.deleted and s.frame_start <= frame <= s.frame_end
        ]
        by_zone: dict[str, object] = {}
        for sub in active:
            cur = by_zone.get(sub.zone_id)
            if cur is None or sub.frame_start >= cur.frame_start:
                by_zone[sub.zone_id] = sub
        return list(by_zone.values())

    @crashlog.guard
    def _refresh_overlay_for_frame(self, defer_hint: bool = False) -> None:
        """Draw the subtitles for the current frame as a player would."""
        if not self.frame_view.overlay_visible():
            return
        if self._result is None or self._cap is None:
            self._refresh_overlay(self.results.current_sub())
            return

        frame = self._slider.value()
        active = self._subs_at_frame(frame)
        if not active:
            self.frame_view.set_overlay([])
            if not defer_hint:
                self._overlay_hint(frame)
            return

        chosen = self.results.current_sub()
        primary = chosen if chosen in active else active[0]
        self._refresh_overlay(primary, extra=active)

    def _overlay_hint(self, frame: int) -> None:
        """Show where the next subtitle is when none is on screen."""
        if self._result is None or not self._fps:
            return
        upcoming = [
            s for s in self._result.subs if not s.deleted and s.frame_start > frame
        ]
        if not upcoming:
            return
        nxt = min(upcoming, key=lambda s: s.frame_start)
        delta = nxt.start_seconds(self._fps) - self._cap.timeline.seconds(frame)
        if delta <= 90:
            self._set_status(
                trf(
                    "No subtitle here · next in {:.1f} s ({})",
                    delta,
                    nxt.zone_name,
                )
            )

    @crashlog.guard
    def _refresh_overlay(self, sub, burst=None, extra=None) -> None:
        """Compose the overlay from visible lines and burst ghosts."""
        if sub is None:
            self.frame_view.set_overlay([])
            return

        preset = self.cfg.active_preset()
        zone = preset.zone_by_id(sub.zone_id) if preset else None
        if zone is None and sub.event_kind == "sign" and self._cap is not None:
            from qiroocr.extraction.signs import sign_zone

            zone = sign_zone(int(self._cap.get(3)), int(self._cap.get(4)))
        style = zone.style if zone else None
        if style is None:
            self.frame_view.set_overlay([])
            return

        def event_style(event, base):
            from qiroocr.models import StyleSpec

            result = StyleSpec.from_dict(base.to_dict())
            if event.font_size:
                result.size = round(event.font_size)
            if event.event_kind == "sign" and event.position:
                point = {"x": event.position[0], "y": event.position[1]}
                for candidate in event.track:
                    if candidate["frame"] <= self._slider.value():
                        point = candidate
                result.alignment = 7
                result.margin_l, result.margin_v = round(point["x"]), round(point["y"])
            return result

        style = event_style(sub, style)

        def visible_text(event):
            return (
                "\n".join(c for c in event.text if not c.isspace())
                if event.writing_mode == "vertical"
                else event.text
            )

        items = [
            OverlayItem(
                text=visible_text(sub), style=style, sub_id=id(sub), primary=True
            )
        ]

        # Other zones visible at the same time, each with its own style.
        for other in extra or []:
            if other is sub:
                continue
            other_zone = preset.zone_by_id(other.zone_id) if preset else None
            items.append(
                OverlayItem(
                    text=visible_text(other),
                    style=event_style(other, other_zone.style if other_zone else style),
                    sub_id=id(other),
                )
            )

        if self.cfg.overlay.get("ghosts", True) and self._result is not None:
            seen = {id(i) for i in ([sub] + list(extra or []))}
            for other in self._burst_siblings(sub, burst):
                if id(other) in seen:
                    continue
                other_zone = preset.zone_by_id(other.zone_id) if preset else None
                items.append(
                    OverlayItem(
                        text=visible_text(other),
                        style=event_style(
                            other, other_zone.style if other_zone else style
                        ),
                        ghost=True,
                        label=_clock(other.start_seconds(self._result.info.fps)),
                        sub_id=id(other),
                    )
                )
        self.frame_view.set_overlay(items)

    def _burst_siblings(self, sub, burst=None) -> list:
        """Return lines in the same burst as ``sub`` for drawing in gray."""
        if burst is not None:
            return [m for m in burst.members if m is not sub]
        if self._result is None:
            return []
        index = self._burst_index()
        return [m for m in index.get(id(sub), []) if m is not sub]

    def _burst_index(self) -> dict:
        """Map id(sub) to burst members; invalidate when results change."""
        if self._bursts_for is self._result and self._bursts_cache is not None:
            return self._bursts_cache
        from qiroocr.extraction.grouping import find_bursts

        index: dict = {}
        if self._result is not None:
            for candidate in find_bursts(
                self._result.subs, self._result.info.fps, self.cfg
            ):
                for member in candidate.members:
                    index[id(member)] = candidate.members
        self._bursts_cache = index
        self._bursts_for = self._result
        return index

    def _on_overlay_moved(self, margin_l: int, margin_r: int, margin_v: int) -> None:
        sub = self.results.current_sub()
        if sub and sub.event_kind == "sign":
            if not sub.original:
                sub.original = sub.snapshot()
            previous = sub.position or [margin_l, margin_v]
            dx, dy = margin_l - previous[0], margin_v - previous[1]
            sub.position = [margin_l, margin_v]
            for point in sub.track:
                point["x"] += dx
                point["y"] += dy
            sub.edited = True
            self._save_session()
            return
        self._apply_style_change(
            margin_l=margin_l, margin_r=margin_r, margin_v=margin_v
        )

    def _on_overlay_scaled(self, size: int) -> None:
        sub = self.results.current_sub()
        if sub and sub.event_kind == "sign":
            if not sub.original:
                sub.original = sub.snapshot()
            sub.font_size = float(size)
            sub.edited = True
            self._save_session()
            return
        self._apply_style_change(size=size)

    def _apply_style_change(self, **changes) -> None:
        """Apply dragging to styles, by default those of all zones."""
        preset = self.cfg.active_preset()
        if preset is None:
            return
        sub = self.results.current_sub()
        if self.cfg.overlay.get("apply_to_all_zones", True):
            targets = preset.zones
        else:
            zone = preset.zone_by_id(sub.zone_id) if sub else None
            targets = [zone] if zone else []

        for zone in targets:
            for key, value in changes.items():
                setattr(zone.style, key, value)
            self.zone_panel.refresh_zone(zone.id)

        suffix = tr(" (all zones)") if len(targets) > 1 else ""
        if "size" in changes:
            self._set_status(
                trf("Font size: {} px", changes["size"]) + suffix
            )
        else:
            self._set_status(
                trf(
                    "Margins: {}/{}/{}",
                    changes.get("margin_l"),
                    changes.get("margin_r"),
                    changes.get("margin_v"),
                )
                + suffix
            )

    def _on_overlay_released(self) -> None:
        self.cfg.save()
        self._set_status(tr("Style updated and saved."), "StatusOk")

    def _current_seconds(self):
        """Time in seconds of the displayed frame (None without video)."""
        if not self._fps or self._cap is None:
            return None
        return self._cap.timeline.seconds(self._slider.value())

    def _set_time_here(self, widget: QTimeEdit) -> None:
        if not self._fps:
            return
        widget.setTime(
            _seconds_to_qtime(self._cap.timeline.seconds(self._slider.value()))
        )

    def _on_global_time(self, _t: QTime) -> None:
        self.cfg.globals["time_start"] = _qtime_string(self._start_time.time())
        self.cfg.globals["time_end"] = _qtime_string(self._end_time.time())
        self._save_timer.start()

    # ── Zones ────────────────────────────────────────────────────────────────
    def _start_add_zone(self) -> None:
        preset = self.cfg.active_preset()
        if preset is None:
            preset = self.cfg.add_preset("Preset 1", *self.frame_view.video_size())
            self.cfg.save()
            self._reload_presets(preset.id)
        if not self.frame_view.has_frame():
            self.zone_panel.set_add_active(False)
            QMessageBox.information(
                self, tr("Add zone"), tr("Open a video first to draw the zone.")
            )
            return
        if self.frame_view.is_adding():
            self.frame_view.cancel_add()
            return
        self.frame_view.begin_add()
        self.zone_panel.set_add_active(True)
        self._set_status(tr("Drag over the frame to draw the zone."))

    def _on_zone_created(self, x: int, y: int, w: int, h: int) -> None:
        preset = self.cfg.active_preset()
        if preset is None:
            return
        base = "Dialogue" if not preset.zones else "Zone"
        zone = Zone(
            name=preset.unique_zone_name(base),
            x=x,
            y=y,
            w=w,
            h=h,
            color=preset.next_color(),
        )
        zone.style.name = preset.unique_style_name(style_name_from(zone.name))
        preset.zones.append(zone)
        if not preset.video_width:
            preset.video_width, preset.video_height = self.frame_view.video_size()
        self.cfg.save()

        self._reload_active_preset_selection(zone.id, trf('Zone "{}" created: {}×{} @ ({},{}).', zone.name, w, h, x, y))

    def _reload_active_preset_selection(self, zone_id: str, status_msg: str) -> None:
        self._load_active_preset()
        self.frame_view.set_selected(zone_id)
        self.zone_panel.set_selected(zone_id)
        self._set_status(status_msg)

    def _auto_detect_zones(self) -> None:
        if self._busy():
            return
        if not self._video_path:
            QMessageBox.information(
                self, tr("Auto-detect dialogue"), tr("Open a video first.")
            )
            return
        preset = self.cfg.active_preset()
        if preset is None:
            preset = self.cfg.add_preset("Preset 1", *self.frame_view.video_size())
            self.cfg.save()
            self._reload_presets(preset.id)
        from qiroocr.workers import AutoZoneWorker

        self._set_busy(True)
        self._progress.setValue(0)
        self._set_status(tr("Auto-detecting dialogue zone…"))
        worker = AutoZoneWorker(
            self._video_path,
            device=str(self.cfg.globals.get("device") or "auto"),
        )
        self._auto_zone_worker = worker
        worker.progress.connect(
            lambda _phase, cur, total, _msg: self._progress.setValue(
                int(cur * 100 / max(1, total))
            )
        )
        worker.done.connect(self._on_auto_zone_done)
        worker.failed.connect(self._on_auto_zone_failed)
        worker.start()

    @crashlog.guard
    def _on_auto_zone_done(self, detected: list, elapsed: float) -> None:
        self._retire_auto_zone_worker()
        self._set_busy(False)
        self._progress.setValue(0)
        if not detected:
            self._set_status(
                tr("No dialogue subtitle band detected in this video."), "StatusWarn"
            )
            return
        preset = self.cfg.active_preset()
        if preset is None:
            return
        last_zone = None
        for cand in detected:
            cand.name = preset.unique_zone_name(cand.name or "Dialogues")
            cand.color = preset.next_color()
            cand.style.name = preset.unique_style_name(style_name_from(cand.name))
            preset.zones.append(cand)
            last_zone = cand
        if not preset.video_width:
            preset.video_width, preset.video_height = self.frame_view.video_size()
        self.cfg.save()
        if last_zone is not None:
            self._reload_active_preset_selection(
                last_zone.id,
                trf(
                    "Detected dialogue zone: {}×{} @ ({},{}) in {:.1f} s.",
                    last_zone.w,
                    last_zone.h,
                    last_zone.x,
                    last_zone.y,
                    elapsed,
                ),
            )

    @crashlog.guard
    def _on_auto_zone_failed(self, msg: str) -> None:
        self._retire_auto_zone_worker()
        self._set_busy(False)
        self._progress.setValue(0)
        if msg == "cancelled":
            self._set_status(tr("Stopped."), "StatusWarn")
            return
        self._set_status(msg, "StatusBad")
        QMessageBox.warning(self, tr("Auto-detect dialogue"), msg)

    def _retire_auto_zone_worker(self) -> None:
        worker = getattr(self, "_auto_zone_worker", None)
        self._auto_zone_worker = None
        if worker is not None and not worker.wait(2000):
            self._retired.append(worker)

    def _on_zone_dragged(self, zone_id: str) -> None:
        self.zone_panel.refresh_zone(zone_id, only_rect=True)

    def _on_zone_edited(self, _zone_id: str) -> None:
        self._save_timer.start()

    def _on_zone_panel_changed(self, zone_id: str) -> None:
        self.frame_view.update()
        self.zone_panel.refresh_zone(zone_id)
        self._save_timer.start()
        self._update_actions()

    def _on_zone_selected_canvas(self, zone_id: str) -> None:
        self.zone_panel.set_selected(zone_id)

    def _on_zone_selected_panel(self, zone_id: str) -> None:
        self.zone_panel.set_selected(zone_id)
        self.frame_view.set_selected(zone_id)

    def _delete_zone(self, zone_id: str) -> None:
        preset = self.cfg.active_preset()
        if preset is None:
            return
        zone = preset.zone_by_id(zone_id)
        if zone is None:
            return
        answer = QMessageBox.question(
            self,
            tr("Delete zone"),
            trf('Delete zone "{}"?', zone.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        preset.zones = [z for z in preset.zones if z.id != zone_id]
        self.cfg.save()
        self._load_active_preset()
        self._set_status(trf('Zone "{}" deleted.', zone.name))

    def _duplicate_zone(self, zone_id: str) -> None:
        preset = self.cfg.active_preset()
        if preset is None:
            return
        zone = preset.zone_by_id(zone_id)
        if zone is None:
            return
        clone = zone.copy_with_new_id(preset.unique_zone_name(zone.name))
        clone.color = preset.next_color()
        clone.style.name = preset.unique_style_name(style_name_from(clone.name))
        clone.style_auto = zone.style_auto
        # Offset so both are visible.
        vw, vh = self.frame_view.video_size()
        clone.y = min(
            clone.y + clone.h + 10, max(0, (vh or clone.y + clone.h) - clone.h)
        )
        preset.zones.append(clone)
        self.cfg.save()
        self._load_active_preset()
        self.frame_view.set_selected(clone.id)
        self.zone_panel.set_selected(clone.id)

    def _edit_style(self, zone_id: str) -> None:
        preset = self.cfg.active_preset()
        zone = preset.zone_by_id(zone_id) if preset else None
        if zone is None:
            return
        from qiroocr.style_dialog import StyleDialog

        dialog = StyleDialog(zone.style, zone.name, self)
        if dialog.exec():
            zone.style = dialog.get_style()
            zone.mark_style_custom()
            self.cfg.save()
            self.zone_panel.refresh_zone(zone_id)
            self._set_status(trf('Style for "{}" updated.', zone.name))

    def _edit_sign_style(self) -> None:
        """Edit preset sign style using the zone style editor."""
        preset = self.cfg.active_preset()
        if preset is None:
            return
        from qiroocr.style_dialog import StyleDialog

        dialog = StyleDialog(preset.sign_style, tr("Signs"), self)
        if dialog.exec():
            preset.sign_style = dialog.get_style()
            self.cfg.save()
            self.zone_panel.refresh_sign_style()
            self._set_status(tr("Sign style updated."))

    # ── Settings ─────────────────────────────────────────────────────────────
    def _open_settings(self) -> None:
        """Show settings within the same tab, caching the page for fast reopening."""
        if getattr(self, "_settings_page", None) is not None:
            return
        self._view_before_settings = self._views.currentWidget()
        page = getattr(self, "_cached_settings_page", None)
        if page is None:
            from qiroocr.settings_dialog import SettingsPage

            page = SettingsPage(self.cfg, self)
            page.saved.connect(self._close_settings_saved)
            page.cancelled.connect(self._close_settings)
            self._cached_settings_page = page
        else:
            page.reload_from_cfg(self.cfg)
        self._settings_page = page
        if self._views.indexOf(page) < 0:
            self._views.addWidget(page)
        self._views.setCurrentWidget(page)
        self._settings_btn.setEnabled(False)
        self._view_prep.setChecked(False)
        self._view_results.setChecked(False)
        self._view_editor.setChecked(False)

    def _close_settings(self) -> None:
        page = getattr(self, "_settings_page", None)
        if page is None:
            return
        self._views.setCurrentWidget(self._view_before_settings or self._hsplit)
        self._settings_page = None
        self._settings_btn.setEnabled(not self._busy())
        on_results = self._views.currentWidget() is self._splitter
        on_editor = self._editor is not None and self._views.currentWidget() is self._editor
        self._view_editor.setChecked(on_editor)
        self._view_prep.setChecked(not on_results and not on_editor)
        self._view_results.setChecked(on_results)
        callback = getattr(self, "_on_settings_closed", None)
        if callback is not None:
            callback()

    def _close_settings_saved(self) -> None:
        self._close_settings()
        self._apply_settings()

    def _apply_settings(self) -> None:
        self._start_time.blockSignals(True)
        self._start_time.setTime(_to_qtime(self.cfg.globals.get("time_start")))
        self._start_time.blockSignals(False)
        if self._result is not None:
            self.results.set_results(
                self._result.subs,
                self._result.info.fps,
                float(self.cfg.lens.get("trigger_below_conf", 85)),
            )
        device = str(self.cfg.globals.get("device") or "")
        if device:
            self._device_lbl.setText(device)
        self._set_status(tr("Settings saved."))

    # ── Per-episode signs ────────────────────────────────────────────────────
    @staticmethod
    def _extract_signs_dict(raw: dict | None) -> dict:
        s = raw or {}
        mode = str(s.get("time_mode") or "global").strip().lower()
        if mode not in ("global", "custom"):
            mode = "global"
        return {
            "enabled": bool(s.get("enabled", False)),
            "time_mode": mode,
            "time_start": str(s.get("time_start") or ""),
            "time_end": str(s.get("time_end") or ""),
        }

    def episode_signs(self) -> dict:
        return dict(self._episode_signs)

    def set_episode_signs(self, raw: dict | None, *, save: bool = True) -> None:
        self._episode_signs = self._extract_signs_dict(raw)
        if not getattr(self, "_shared_cfg_mode", False):
            self.cfg.signs.update(self._episode_signs)
            if save:
                self._save_timer.start()
        self._sync_signs_ui()
        self._update_actions()

    def _sync_signs_ui(self) -> None:
        self.zone_panel.set_signs_state(self._episode_signs)

    def _on_signs_changed(self) -> None:
        self._episode_signs = self._extract_signs_dict(self.zone_panel.signs_state())
        if not getattr(self, "_shared_cfg_mode", False):
            self.cfg.signs.update(self._episode_signs)
            self._save_timer.start()
        self._update_actions()

    # ── Extraction ───────────────────────────────────────────────────────────
    def _start_extraction(self) -> None:
        if self._busy():
            return
        if not self._video_path:
            QMessageBox.information(self, tr("Extract"), tr("Open a video first."))
            return
        preset = self.cfg.active_preset()
        signs_on = bool(self._episode_signs.get("enabled"))
        has_zones = bool(preset and preset.enabled_zones())
        if not has_zones and not signs_on:
            QMessageBox.information(
                self,
                tr("Extract"),
                tr(
                    "Define at least one active zone (or enable Signs) before extracting.\n\n"
                    'Click "+ Add zone" and drag over the frame.'
                ),
            )
            return

        if preset is not None:
            for zone in preset.enabled_zones():
                start, end = zone.effective_times(self.cfg.globals)
                if end and start >= end:
                    QMessageBox.warning(
                        self,
                        tr("Time range"),
                        trf('Zone "{}" starts at {} and ends at {}.', zone.name, start, end),
                    )
                    return

        if signs_on and self._episode_signs.get("time_mode") == "custom":
            s_start = self._episode_signs.get("time_start") or "00:00:00"
            s_end = self._episode_signs.get("time_end") or ""
            if s_end and s_start >= s_end:
                QMessageBox.warning(
                    self,
                    tr("Time range"),
                    trf("Signs start at {} and end at {}.", s_start, s_end),
                )
                return

        if self.extraction_gate is not None and not self.extraction_gate(self):
            return

        self.cfg.save()
        resume = (
            self._session
            if (self._session is not None and self._session.can_resume())
            else None
        )
        self._set_busy(True)
        self.results.clear()
        self._result = None
        self._progress.setValue(0)
        self._set_status(
            tr("Resuming where it stopped…") if resume else tr("Loading OCR models…")
        )

        from qiroocr.models import Preset
        from qiroocr.workers import ExtractWorker

        run_preset = preset if preset is not None else Preset(name="Signs")
        self._worker = ExtractWorker(
            self._video_path,
            run_preset,
            self.cfg,
            resume=resume,
            signs_override=dict(self._episode_signs),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _stop_extraction(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._stop_btn.setEnabled(False)
            self._set_status(tr("Stopping…"), "StatusWarn")
        if getattr(self, "_auto_zone_worker", None) is not None:
            self._auto_zone_worker.cancel()
            self._stop_btn.setEnabled(False)
            self._set_status(tr("Stopping…"), "StatusWarn")

    def _on_progress(self, phase: str, done: int, total: int, msg: str) -> None:
        clock = time.monotonic()
        state = getattr(self, "_phase_rate", None)
        if state is None or state[0] != phase or done < state[2]:
            state = self._phase_rate = (phase, clock, done)
        elapsed = clock - state[1]
        if elapsed > 0.2 and done > state[2]:
            unit = tr("frames") if phase == "ocr" else tr("lines")
            self._speed_lbl.setText(f"{(done - state[2]) / elapsed:.1f} {unit}/s")
        pct = int(done / total * 100) if total else 0
        self._progress.setValue(pct)
        self._update_device_label(phase, msg)
        if phase == "prep":
            self._progress.setFormat("")
            self._set_status(msg or tr("Preparing…"), "StatusWarn")
        elif phase == "lens":
            self._progress.setFormat(f"Lens {done}/{total}")
            self._set_status(
                trf("Google Lens: {}/{} lines  {}", done, total, msg), "StatusWarn"
            )
        elif phase == "gemini":
            self._progress.setFormat(
                f"Gemini {done}/{total}" if total else "Gemini"
            )
            self._set_status(f"Gemini: {msg}".strip(), "StatusWarn")
        elif phase == "cleanup":
            self._progress.setFormat(trf("Language {}/{}", done, total))
            self._set_status(
                trf("Language cleanup: {}/{}  {}", done, total, msg), "StatusWarn"
            )
        elif phase in ("temporal", "time", "times"):
            self._progress.setFormat(
                trf("Time {}/{}", done, total) if total else tr("Time")
            )
            self._set_status(
                trf("Timing boundaries: {}/{}  {}", done, total, msg).strip(),
                "StatusWarn",
            )
        elif phase in ("validate", "validation", "onejev"):
            self._progress.setFormat(
                f"Validation {done}/{total}" if total else tr("Validation")
            )
            self._set_status(
                trf("Visual validation: {}/{}  {}", done, total, msg).strip(),
                "StatusWarn",
            )
        elif phase == "device":
            self._progress.setFormat("")
            self._set_status(msg or tr("OCR device…"), "StatusWarn")
        else:
            self._progress.setFormat(f"{done}/{total}  ({pct}%)")
            self._set_status(
                trf("Extracting: {}/{} frames  ·  {}", done, total, msg), "StatusWarn"
            )
        self.queue_progress.emit(pct, phase)

    def _update_device_label(self, phase: str, msg: str) -> None:
        text = (msg or "").strip()
        if phase == "device" and text:
            self._device_lbl.setText(text[:90])
            self._device_lbl.setToolTip(text)
            return
        lower = text.lower()
        if not text:
            return
        if any(token in lower for token in ("gpu", "cpu", "cuda", "device=")):
            self._device_lbl.setText(text[:90])
            self._device_lbl.setToolTip(text)

    @crashlog.guard
    def _on_finished(self, result) -> None:
        self._result = result
        self._session = None
        self._set_busy(False)
        self._progress.setValue(100)
        self._progress.setFormat("")
        self._refresh_results()
        self._save_btn.setEnabled(bool(result.subs))
        self._view_results.setEnabled(True)
        self._view_editor.setEnabled(True)
        self._set_view("editor")

        written = self._write_files(result)
        summary = self._summary(result, written)
        self._set_status(summary["status"], "StatusOk")
        self._last_summary = summary
        from_queue = self.queue_mode
        self.extraction_ended.emit("ok")
        if not from_queue:
            self._show_summary_dialog(tr("Extraction complete"), summary)

    @crashlog.guard
    def _on_failed(self, message: str) -> None:
        self._set_busy(False)
        self._progress.setValue(0)
        self._progress.setFormat("")
        self._set_status(tr("Extraction failed."), "StatusError")
        from_queue = self.queue_mode
        self.extraction_ended.emit("failed: " + str(message))
        if not from_queue:
            QMessageBox.critical(
                self, tr("Extraction"), trf("Could not complete:\n\n{}", message)
            )

    @crashlog.guard
    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self._progress.setValue(0)
        self._progress.setFormat("")
        self._set_status(tr("Extraction stopped."), "StatusWarn")
        self.extraction_ended.emit("cancelled")

    # ── Cleanup and grouping ─────────────────────────────────────────────────
    def _run_cleanup(self) -> None:
        """Rerun language cleanup on the extracted results."""
        if self._result is None or self._busy() or not self._video_path:
            return
        preset = self.cfg.active_preset()
        if preset is None:
            return

        from qiroocr.cleanup.runner import find_suspicious
        from qiroocr.workers import CleanupWorker

        pending = find_suspicious(self._result.by_zone, self.cfg)
        if not pending:
            QMessageBox.information(
                self,
                tr("Language cleanup"),
                tr(
                    "No lines appear to be in another language.\n\n"
                    "Adjust the threshold in Settings ▸ Extra."
                ),
            )
            return

        answer = QMessageBox.question(
            self,
            tr("Language cleanup"),
            trf(
                "{} line(s) do not appear to be in the expected language.\n\n"
                "Google Lens will reread them: lines it can read will be corrected, "
                "and lines it cannot read will be deleted (you can restore them).\n\nContinue?",
                len(pending),
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self._set_busy(True)
        self._set_status(
            trf("Checking the language of {} lines…", len(pending)), "StatusWarn"
        )
        self._worker = CleanupWorker(
            self._video_path, preset.enabled_zones(), self._result.by_zone, self.cfg
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_cleanup_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _retry_lens(self) -> None:
        """Retry Lens only for failed or pending lines."""
        if self._result is None or self._busy() or not self._video_path:
            return
        preset = self.cfg.active_preset()
        if preset is None:
            return

        from qiroocr.lens.refine import pending_retries
        from qiroocr.workers import LensRetryWorker

        targets = pending_retries(self._result.by_zone)
        if not targets:
            QMessageBox.information(
                self, tr("Retry Lens"), tr("No lines left pending Lens review.")
            )
            return

        reasons = {s.lens_error for s in targets if s.lens_error}
        detail = (tr("\n\nLast error:\n  ") + list(reasons)[0][:300]) if reasons else ""
        answer = QMessageBox.question(
            self,
            tr("Retry Lens"),
            trf(
                "{} line(s) received no response from Google Lens.\n\n"
                "Only those lines will be resent: OCR will not be repeated.{}\n\nContinue?",
                len(targets),
                detail,
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self._set_busy(True)
        self._set_status(
            trf("Retrying {} lines with Lens…", len(targets)), "StatusWarn"
        )
        self._worker = LensRetryWorker(
            self._video_path,
            preset.enabled_zones(),
            self._result.by_zone,
            targets,
            self.cfg,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_retry_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    @crashlog.guard
    def _on_retry_done(self, solved: int, note: str) -> None:
        self._set_busy(False)
        self._progress.setValue(100)
        self._progress.setFormat("")
        self._refresh_results()
        self._save_btn.setEnabled(True)

        left = sum(1 for s in self._result.subs if s.needs_lens_retry())
        if solved:
            self._set_status(
                trf("Lens resolved {} more line(s).", solved), "StatusOk"
            )
        else:
            self._set_status(
                tr("Lens still has not responded for those lines."), "StatusWarn"
            )

        detail = [trf("Resolved in this attempt: {}.", solved)]
        if left:
            detail.append(trf("Still pending: {}.", left))
            detail.append("")
            detail.append(
                tr(
                    'If the problem persists, check your connection and use "Test connection" '
                    "in Settings ▸ Google Lens."
                )
            )
        else:
            detail.append(tr("Nothing left pending."))
        if note:
            detail += ["", note]
        QMessageBox.information(self, tr("Retry Lens"), "\n".join(detail))

    @crashlog.guard
    def _on_cleanup_done(self, report) -> None:
        self._set_busy(False)
        self._progress.setValue(100)
        self._progress.setFormat("")
        self._result.cleanup_report = report
        self._refresh_results()
        self._save_btn.setEnabled(True)
        self._set_status(report.summary(), "StatusOk")

        detail = [report.summary(), ""]
        if report.changed:
            detail.append(tr("Corrected with Lens:"))
            detail += [f'  "{s.paddle_text}" → "{s.text}"' for s in report.changed[:12]]
        if report.deleted:
            detail.append("")
            detail.append(tr("Deleted (Lens read nothing):"))
            detail += [f'  "{s.paddle_text}"' for s in report.deleted[:12]]
            detail.append("")
            detail.append(
                tr('Show them in the table with "Show deleted": restore them with one click.')
            )
        if report.flagged:
            detail.append("")
            detail.append(
                trf(
                    "{} flagged for review: both engines detected a different script "
                    "there, so it may be real text.",
                    len(report.flagged),
                )
            )
        if report.note:
            detail += ["", report.note]
        QMessageBox.information(self, tr("Language cleanup"), "\n".join(detail))

    @crashlog.guard
    def _merge_selected(self, chosen: list) -> None:
        """Manually group the lines selected in the table."""
        if self._result is None or len(chosen) < 2:
            return
        from qiroocr.extraction.grouping import AUTO, Burst
        from qiroocr.group_dialog import GroupDialog

        zones = {s.zone_name for s in chosen}
        if len(zones) > 1:
            answer = QMessageBox.question(
                self,
                tr("Group"),
                trf(
                    "The selected lines are from {} different zones ({}).\n\n"
                    "Grouping them will leave one line, with the style of the surviving line. "
                    "Continue?",
                    len(zones),
                    ", ".join(sorted(zones)),
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        burst = Burst(
            members=list(chosen), kind=AUTO, reason=tr("manual grouping from the table")
        )
        dialog = GroupDialog([burst], self._result.info.fps, self.cfg, self)
        dialog.burst_focused.connect(self._on_burst_focused)
        dialog.exec()

        if dialog.applied_count():
            self._result.grouped += dialog.applied_count()
            self._refresh_results()
            self._save_btn.setEnabled(True)
            self._session_timer.start()
            self._set_status(
                tr("Lines grouped. Save to export them again."), "StatusOk"
            )

    def _open_suggestions(self) -> None:
        """Show a dialog to confirm uncertain bursts."""
        if self._result is None or not self._result.suggestions:
            return
        from qiroocr.group_dialog import GroupDialog

        dialog = GroupDialog(
            self._result.suggestions, self._result.info.fps, self.cfg, self
        )
        dialog.burst_focused.connect(self._on_burst_focused)
        dialog.exec()

        applied = dialog.applied_count()
        self._result.suggestions = dialog.pending()
        self._result.grouped += applied
        self._refresh_results()
        if applied:
            self._save_btn.setEnabled(True)
            self._set_status(
                trf("{} burst(s) grouped. Save to export again.", applied), "StatusOk"
            )

    def _on_burst_focused(self, burst) -> None:
        """Show the burst selected in the dialog over the frame."""
        if not burst.members:
            return
        self._seek_frame(burst.members[0].frame_start)
        if self.frame_view.overlay_visible():
            best = max(burst.members, key=lambda m: len(m.text))
            self._refresh_overlay(best, burst)

    @crashlog.guard
    def _refresh_results(self) -> None:
        if self._result is None:
            return
        self._bursts_cache = None
        self.results.set_results(
            self._result.subs,
            self._result.info.fps,
            float(self.cfg.lens.get("trigger_below_conf", 85)),
        )
        self.results.set_suggestions(len(self._result.suggestions))

    # ── Output & open with default app ───────────────────────────────────────
    def _write_files(self, result) -> list[Path]:
        preset = self.cfg.active_preset()
        if preset is None or not self._video_path:
            return []
        from qiroocr.extraction.runner import write_outputs

        try:
            written = write_outputs(result, preset, self.cfg, self._video_path)
        except OSError as exc:
            QMessageBox.critical(
                self, tr("Save"), trf("Could not write the files:\n{}", exc)
            )
            return []
        self._last_written = [Path(p) for p in written]
        self._update_open_sub_button()
        return written

    def _save_outputs(self) -> None:
        if self._result is None or self._busy():
            return
        written = self._write_files(self._result)
        if written:
            self._set_status(
                tr("Saved: ") + ", ".join(p.name for p in written), "StatusOk"
            )

    def _existing_subtitle_files(self) -> list[Path]:
        """Return existing generated ``.ass`` / ``.srt`` files for this video."""
        candidates: list[Path] = []
        seen: set[str] = set()
        for p in self._last_written:
            path = Path(p)
            key = os.path.normcase(str(path))
            if key not in seen and path.is_file():
                candidates.append(path)
                seen.add(key)
        if self._video_path:
            video = Path(self._video_path)
            if self.cfg.output.get("save_in_video_dir", True):
                out_dir = video.parent
            else:
                raw_out = (self.cfg.output.get("output_dir") or "").strip()
                out_dir = Path(raw_out) if raw_out else video.parent
            for ext in (".ass", ".srt"):
                cand = out_dir / f"{video.stem}{ext}"
                key = os.path.normcase(str(cand))
                if key not in seen and cand.is_file():
                    candidates.append(cand)
                    seen.add(key)
        return candidates

    def _update_open_sub_button(self) -> None:
        files = self._existing_subtitle_files()
        self._open_sub_btn.setEnabled(bool(files))
        if self._editor is not None:
            self._editor.set_subtitle_files(files)
        if files:
            names = ", ".join(p.name for p in files)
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

    def _open_subtitle_menu(self) -> None:
        files = self._existing_subtitle_files()
        if not files:
            QMessageBox.information(
                self, tr("Open subtitle"), tr("No generated .ass or .srt file found yet.")
            )
            return
        if len(files) == 1:
            self._open_subtitle_file(files[0])
            return
        menu = QMenu(self)
        for p in files:
            menu.addAction(
                trf("Open {}", p.name),
                lambda _c=False, target=p: self._open_subtitle_file(target),
            )
        menu.exec(self._open_sub_btn.mapToGlobal(self._open_sub_btn.rect().bottomLeft()))

    def _show_summary_dialog(self, title: str, summary: dict) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(summary["detail"])
        files = [Path(p) for p in summary.get("files", []) if Path(p).is_file()]
        if not files:
            files = self._existing_subtitle_files()
        actions: list[tuple[object, Path]] = []
        for path in files:
            btn = box.addButton(
                trf("Open {}", path.suffix), QMessageBox.ButtonRole.ActionRole
            )
            actions.append((btn, path))
        ok_btn = box.addButton(QMessageBox.StandardButton.Ok)
        box.setDefaultButton(ok_btn)
        box.exec()
        clicked = box.clickedButton()
        for btn, path in actions:
            if clicked is btn:
                self._open_subtitle_file(path)
                break

    def _summary(self, result, written: list[Path]) -> dict:
        low = sum(
            1
            for s in result.subs
            if not s.deleted
            and (
                s.flagged
                or s.validation_status in ("review", "failed")
                or s.confidence * 100
                < float(self.cfg.lens.get("trigger_below_conf", 85))
            )
        )
        lens = sum(r.lens_fixed for r in result.reports)
        status = (
            trf("{} lines in {}", result.total(), _hms(result.elapsed))
            + trf("  ·  {} need review", low)
            + (trf("  ·  {} via Lens", lens) if lens else "")
            + (trf("  ·  {} grouped", result.grouped) if result.grouped else "")
        )

        lines = [
            trf("Extracted {} lines in {}.", result.total(), _hms(result.elapsed)),
            "",
        ]
        for report in result.reports:
            lines.append(
                trf(
                    "  · {}: {} lines ({} below the confidence threshold)",
                    report.zone_name,
                    report.subs,
                    report.low_conf,
                )
            )
        times = getattr(result, "phase_times", None) or {}
        if times:
            from qiroocr.extraction.runner import PHASE_LABELS

            total = max(result.elapsed, 1e-9)
            lines += ["", tr("Time per phase:")]
            for key, secs in times.items():
                if secs >= 0.5:
                    label = tr(PHASE_LABELS.get(key, key))
                    lines.append(
                        f"  · {label}: {_hms(secs)} ({secs / total * 100:.0f} %)"
                    )
        pending = sum(
            1
            for s in result.subs
            if not s.deleted and s.validation_status == "failed"
        )
        if pending:
            lines.append(
                trf(
                    "Validation: {} pending; validation can be resumed from the session.",
                    pending,
                )
            )
        if result.lens_note:
            lines += ["", result.lens_note]
        if result.cleanup_report is not None:
            lines += ["", result.cleanup_report.summary()]
            if result.cleanup_report.deleted:
                lines.append(
                    tr('Deleted lines can be viewed and restored with "Show deleted".')
                )
        if result.grouped:
            lines += ["", trf("Merged {} burst(s) of split lines.", result.grouped)]
        if result.suggestions:
            lines.append(
                trf(
                    'There are {} uncertain burst(s): review them using "Suggestions".',
                    len(result.suggestions),
                )
            )
        if written:
            lines += ["", tr("Generated files:")] + [f"  {p}" for p in written]
        else:
            lines += ["", tr("No files generated (check Settings ▸ Output).")]

        lines += [
            "",
            tr("In the table you can:"),
            tr('  · check "Show subtitle" to display it over the video'),
            tr("  · select multiple lines to group them, or delete them with Del"),
            tr("  · sort by clicking any column header"),
        ]
        return {"status": status, "detail": "\n".join(lines), "files": list(written)}

    # ── UI state ─────────────────────────────────────────────────────────────
    def _busy(self) -> bool:
        return (self._worker is not None and self._worker.isRunning()) or (
            getattr(self, "_auto_zone_worker", None) is not None
            and self._auto_zone_worker.isRunning()
        )

    def _retire_worker(self) -> None:
        """Release the finished thread safely after ``run()`` completes."""
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        if not worker.wait(5000):
            self._retired.append(worker)

    def _set_busy(self, busy: bool) -> None:
        if not busy:
            self._retire_worker()
        for widget in (
            self._open_btn,
            self._preset_combo,
            self._preset_btn,
            self._settings_btn,
            self._extract_btn,
            self._slider,
            self._start_time,
            self._end_time,
        ):
            widget.setEnabled(not busy)
        self.zone_panel.set_enabled_actions(not busy)
        self._stop_btn.setEnabled(busy)
        self._save_btn.setEnabled(not busy and self._result is not None)
        self._open_sub_btn.setEnabled(not busy and bool(self._existing_subtitle_files()))
        if not busy:
            self._update_actions()

    def _show_summary(self) -> None:
        """Show the last completion summary dialog."""
        summary = getattr(self, "_last_summary", None)
        if summary is None and self._result is not None:
            summary = self._summary(self._result, self._last_written)
        if summary:
            self._show_summary_dialog(tr("Extraction summary"), summary)

    def _update_actions(self) -> None:
        self._summary_btn.setEnabled(self._result is not None)
        self._view_results.setEnabled(self._result is not None)
        self._view_editor.setEnabled(self._result is not None)
        self._open_sub_btn.setEnabled(
            not self._busy() and bool(self._existing_subtitle_files())
        )
        preset = self.cfg.active_preset()
        has_zone = bool(preset and preset.enabled_zones())
        signs_on = bool(getattr(self, "_episode_signs", {}).get("enabled"))
        ready = bool(self._video_path) and (has_zone or signs_on)
        if not self._busy():
            self._extract_btn.setEnabled(ready)
            self._slider.setEnabled(self._frames > 1)
        if not self._video_path:
            self._set_status(tr("Open a video to get started."))
        elif not has_zone and not signs_on:
            self._set_status(tr("Add at least one zone over the subtitle area."))

    def _set_status(self, text: str, kind: str = "Status") -> None:
        self._status.setText(text)
        if self._status.objectName() != kind:
            self._status.setObjectName(kind)
            self._status.style().unpolish(self._status)
            self._status.style().polish(self._status)

    def _on_escape(self) -> None:
        if self.frame_view.is_adding():
            self.frame_view.cancel_add()
        elif self._busy():
            self._stop_extraction()

    # ── Geometry ─────────────────────────────────────────────────────────────
    def _restore_geometry(self) -> None:
        geo = self.cfg.ui.get("window")
        if isinstance(geo, list) and len(geo) == 4:
            try:
                self.setGeometry(*(int(v) for v in geo))
            except (TypeError, ValueError):
                pass
        sizes = self.cfg.ui.get("splitter")
        if isinstance(sizes, list) and len(sizes) == 2:
            try:
                self._splitter.setSizes([int(v) for v in sizes])
            except (TypeError, ValueError):
                pass
        hsizes = self.cfg.ui.get("hsplitter")
        if isinstance(hsizes, list) and len(hsizes) == 2:
            try:
                self._hsplit.setSizes([int(v) for v in hsizes])
            except (TypeError, ValueError):
                pass

    def closeEvent(self, event) -> None:
        if self._busy():
            answer = QMessageBox.question(
                self,
                tr("Exit"),
                tr("A task is running. Stop it and exit?"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            worker = self._worker
            if worker is not None and worker.isRunning():
                worker.cancel()
            if worker is not None and not worker.wait(5000):
                event.ignore()
                self._set_status(tr("Waiting for the task to stop…"), "StatusWarn")
                QTimer.singleShot(200, self.close)
                return

        self._play_timer.stop()
        self._scrub.stop()
        if self._save_timer.isActive():
            self._save_timer.stop()
        try:
            if self._session_timer.isActive():
                self._session_timer.stop()
            self._save_session()

            if self.parentWidget() is None:
                geo = self.geometry()
                self.cfg.ui["window"] = [geo.x(), geo.y(), geo.width(), geo.height()]
            self.cfg.ui["splitter"] = self._splitter.sizes()
            self.cfg.ui["hsplitter"] = self._hsplit.sizes()
            self.cfg.save()
        except Exception:                   # noqa: BLE001
            import traceback

            crashlog.write("Error closing the window", traceback.format_exc())
        finally:
            if self._preview_reader is not None:
                self._preview_reader._on_frame = None
                self._preview_reader.close()
                self._preview_reader = None
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        super().closeEvent(event)


# ── Helpers ──────────────────────────────────────────────────────────────────
def _hms(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _clock(seconds: float) -> str:
    """``m:ss.cc`` — short label for burst ghosts."""
    cs = max(0, int(round(seconds * 100)))
    m, rem = divmod(cs, 6000)
    s, c = divmod(rem, 100)
    return f"{m:d}:{s:02d}.{c:02d}"


def _to_qtime(text: str | None) -> QTime:
    t = QTime.fromString(
        text or "00:00:00", "HH:mm:ss.zzz" if "." in (text or "") else "HH:mm:ss"
    )
    return t if t.isValid() else QTime(0, 0, 0)


def _when(timestamp: float) -> str:
    return time.strftime(tr("%d/%m at %H:%M"), time.localtime(timestamp or time.time()))


def _seconds_to_qtime(seconds: float) -> QTime:
    return QTime(0, 0, 0).addMSecs(min(86399999, max(0, round(seconds * 1000))))


def _qtime_string(value):
    return value.toString("HH:mm:ss.zzz" if value.msec() else "HH:mm:ss")
