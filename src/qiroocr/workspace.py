"""Multi-episode workspace with tabs and a production queue.

Each tab contains an embedded MainWindow with its own video, zones, results, and
session. Tabs use separate configuration copies by default, or can share the
first tab's configuration. The priority queue serializes CPU/GPU extraction
while allowing lightweight remote/post stages to overlap.
"""
from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qiroocr import APP_NAME, __version__
from qiroocr.config import APP_ROOT, AppConfig
from qiroocr.i18n import tr, trf
from qiroocr.theme import ensure_app_stylesheet

if TYPE_CHECKING:
    from qiroocr.main_window import MainWindow

_TAB_CONFIGS = APP_ROOT / ".cache" / "tabs"

_VIDEO_FILTER = (
    "Videos (*.mp4 *.mkv *.avi *.mov *.m4v *.ts *.webm);;All (*)"
)

WAITING, RUNNING, DONE, FAILED, CANCELLED = (
    "Waiting",
    "Running",
    "Done",
    "Error",
    "Canceled",
)


def _extract_signs_dict(signs: dict | None) -> dict:
    src = dict(signs or {})
    return {
        "enabled": bool(src.get("enabled", False)),
        "time_mode": (
            "custom" if str(src.get("time_mode") or "global") == "custom" else "global"
        ),
        "time_start": str(src.get("time_start") or ""),
        "time_end": str(src.get("time_end") or ""),
    }


@dataclass
class Job:
    tab: "MainWindow"
    status: str = WAITING
    pct: int = 0
    phase: str = ""
    detail: str = ""
    started: float = 0.0
    ended: float = 0.0
    manual: bool = False        # Started from the tab's Start button.
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


def _fmt_secs(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class QueueWindow(QDialog):
    """Production queue that can be opened and reordered at any time."""

    def __init__(self, workspace: "Workspace") -> None:
        super().__init__(workspace)
        self.ws = workspace
        self.setWindowTitle(tr("Production queue"))
        ensure_app_stylesheet(self)
        self.resize(760, 420)
        self.setModal(False)
        lay = QVBoxLayout(self)
        self.info = QLabel()
        lay.addWidget(self.info)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [tr("#"), tr("Episode"), tr("Status"), tr("Progress"), tr("Time")]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (0, 2, 3, 4):
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellDoubleClicked.connect(lambda row, _c: self._goto(row))
        lay.addWidget(self.table)
        row = QHBoxLayout()
        self.up = QPushButton(tr("▲ Up"))
        self.down = QPushButton(tr("▼ Down"))
        self.remove = QPushButton(tr("Remove"))
        self.goto = QPushButton(tr("Go to tab"))
        self.pause = QPushButton(tr("⏸ Pause queue"))
        self.clear = QPushButton(tr("Clear finished"))
        for b in (self.up, self.down, self.remove, self.goto):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.clear)
        row.addWidget(self.pause)
        lay.addLayout(row)
        self.up.clicked.connect(lambda: self._move(-1))
        self.down.clicked.connect(lambda: self._move(1))
        self.remove.clicked.connect(self._remove)
        self.goto.clicked.connect(lambda: self._goto(self.table.currentRow()))
        self.pause.clicked.connect(self.ws.toggle_pause)
        self.clear.clicked.connect(self.ws.clear_finished)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def _selected(self) -> int:
        return self.table.currentRow()

    def _move(self, delta: int) -> None:
        row = self._selected()
        new = self.ws.move_job(row, delta)
        self.refresh()
        if new is not None:
            self.table.selectRow(new)

    def _remove(self) -> None:
        row = self._selected()
        if row >= 0:
            self.ws.remove_job(row)
            self.refresh()

    def _goto(self, row: int) -> None:
        if 0 <= row < len(self.ws.jobs):
            self.ws.show_tab(self.ws.jobs[row].tab)

    def refresh(self) -> None:
        jobs = self.ws.jobs
        keep = self._selected()
        self.table.setRowCount(len(jobs))
        now = time.time()
        for r, job in enumerate(jobs):
            took = (job.ended or now) - job.started if job.started else 0
            status = tr(job.status) + (
                f" · {tr(job.phase)}" if job.status == RUNNING and job.phase else ""
            )
            values = [
                str(r + 1),
                self.ws.tab_name(job.tab),
                status,
                f"{job.pct} %"
                if job.status == RUNNING
                else ("100 %" if job.status == DONE else ""),
                _fmt_secs(took) if took else "",
            ]
            for c, value in enumerate(values):
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(r, c, item)
                item.setText(value)
                tip = job.detail if c == 2 and job.detail else ""
                item.setToolTip(tip)
        if 0 <= keep < len(jobs):
            self.table.selectRow(keep)
        waiting = sum(j.status == WAITING for j in jobs)
        state = tr("Queue paused") if self.ws.paused else tr("Queue running")
        self.info.setText(
            f"{state}  ·  {trf('{} waiting', waiting)}  ·  {trf('{} in total', len(jobs))}  ·  "
            + tr("double-click to go to the tab")
        )
        self.pause.setText(
            tr("▶ Resume queue") if self.ws.paused else tr("⏸ Pause queue")
        )


class Workspace(QMainWindow):
    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{__version__}")
        ensure_app_stylesheet(self)
        self.resize(1400, 880)
        self.jobs: list[Job] = []
        self.paused = False
        self._launching = False
        self._queue_window: QueueWindow | None = None
        self._tab_files: dict[int, Path] = {}

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.new_btn = QPushButton(tr("+ New episode"))
        self.new_btn.setToolTip(tr("Open one or more videos, each in its own tab."))
        self.enqueue_btn = QPushButton(tr("Add to queue"))
        self.enqueue_btn.setToolTip(tr("Adds this tab's episode to the production queue."))
        self.enqueue_all_btn = QPushButton(tr("Add all to queue"))
        self.queue_btn = QPushButton(tr("Production queue"))
        self.settings_btn = QPushButton(tr("Settings"))
        self.settings_btn.setToolTip(
            tr("General settings. They can be changed without any video open.")
        )
        self.shared = QCheckBox(tr("Same settings in all tabs"))
        self.shared.setToolTip(
            tr(
                "All tabs use the same presets, zones and settings as the first tab. "
                "Useful for several episodes of the same series."
            )
        )
        for w in (self.new_btn, self.enqueue_btn, self.enqueue_all_btn):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.shared)
        bar.addWidget(self.queue_btn)
        bar.addWidget(self.settings_btn)
        lay.addLayout(bar)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._welcome())
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        # Avoid native document mode's white background; use theme colors for tabs.
        from qiroocr.theme import C

        self.tabs.setStyleSheet(
            f"QTabBar {{ background: {C['bg']}; }}"
            f"QTabBar::tab {{ background: {C['bg']}; color: {C['muted']}; padding: 6px 14px; }}"
            f"QTabBar::tab:selected {{ color: {C['text']}; border-bottom: 2px solid {C['accent']}; }}"
        )
        self.stack.addWidget(self.tabs)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.setAcceptDrops(True)

        self.new_btn.clicked.connect(self.open_episodes)
        self.enqueue_btn.clicked.connect(lambda: self.enqueue(self.current_tab()))
        self.enqueue_all_btn.clicked.connect(self.enqueue_all)
        self.queue_btn.clicked.connect(self.show_queue)
        self.settings_btn.clicked.connect(self.open_settings)
        self.shared.toggled.connect(self._set_shared)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        QShortcut(QKeySequence("Ctrl+T"), self, self.open_episodes)
        QShortcut(QKeySequence("Ctrl+O"), self, self.open_episodes)
        QShortcut(QKeySequence("Ctrl+Shift+Q"), self, self.show_queue)

        self.main_cfg = AppConfig.load(config_path)
        self._base_signs = _extract_signs_dict(self.main_cfg.signs)
        self.shared.blockSignals(True)
        self.shared.setChecked(bool(self.main_cfg.ui.get("shared_config", False)))
        self.shared.blockSignals(False)
        self._restore_geometry()
        self._update_queue_button()
        self._update_empty()

    def _welcome(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addStretch(2)
        title = QLabel(APP_NAME)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 34px; font-weight: 600;")
        lay.addWidget(title)
        sub = QLabel(tr("Extract burned-in subtitles from your episodes"))
        sub.setObjectName("Hint")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(sub)
        lay.addSpacing(18)
        row = QHBoxLayout()
        row.addStretch(1)
        btn = QPushButton(tr("Open episodes…"))
        btn.setObjectName("Primary")
        btn.setMinimumWidth(220)
        btn.setMinimumHeight(40)
        btn.clicked.connect(self.open_episodes)
        row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)
        hint = QLabel(tr("or drag one or more videos here  ·  Ctrl+O"))
        hint.setObjectName("Hint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(hint)
        lay.addStretch(3)
        return page

    def _update_empty(self) -> None:
        has = self.tabs.count() > 0
        self.stack.setCurrentWidget(self.tabs if has else self.stack.widget(0))
        for w in (self.enqueue_btn, self.enqueue_all_btn):
            w.setEnabled(has)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        exts = (".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".webm")
        paths = [
            u.toLocalFile()
            for u in event.mimeData().urls()
            if u.toLocalFile().lower().endswith(exts)
        ]
        if not paths:
            return
        self.tabs.setUpdatesEnabled(False)
        try:
            for path in paths:
                self._make_tab(path)
        finally:
            self.tabs.setUpdatesEnabled(True)

    # ── Tabs ─────────────────────────────────────────────────────────────────
    def _make_tab(self, video: str | None) -> "MainWindow":
        from qiroocr.main_window import MainWindow

        uses_main = any(
            self.tabs.widget(i).cfg is self.main_cfg for i in range(self.tabs.count())
        )
        # Construct MainWindow directly as a child widget of self.tabs (never as a
        # top-level window before addTab) so the workspace HWND never flashes or recreates.
        if self.shared.isChecked() or not uses_main:
            tab = MainWindow(cfg=self.main_cfg, parent=self.tabs, embedded=True)
            tab._shared_preset_sig = self._preset_fingerprint(self.main_cfg)
        else:
            indep = self._independent_config()
            tab = MainWindow(cfg_path=indep, parent=self.tabs, embedded=True)
            self._tab_files[id(tab)] = tab.cfg.path
        # Enable each tab's shortcuts only while visible to avoid ambiguity.
        for sc in tab.findChildren(QShortcut):
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        tab.extraction_gate = self._gate
        tab.video_changed.connect(lambda path, t=tab: self._on_video(t, path))
        tab.queue_progress.connect(
            lambda pct, phase, t=tab: self._on_progress(t, pct, phase)
        )
        tab.extraction_ended.connect(lambda status, t=tab: self._on_ended(t, status))
        tab._open_btn.hide()        # Episodes open from the workspace.
        tab._settings_btn.hide()    # Settings live in the workspace top bar.
        tab._shared_cfg_mode = self.shared.isChecked()
        if tab.cfg is not self.main_cfg:
            tab.set_episode_signs(self._base_signs, save=False)
        index = self.tabs.addTab(tab, trf("Episode {}", self.tabs.count() + 1))
        self.tabs.setCurrentIndex(index)
        self._update_empty()
        if video:
            tab._load_video(video, asynchronous=True)
        return tab

    def _independent_config(self) -> Path:
        """Copy config.json for a tab with its own configuration."""
        _TAB_CONFIGS.mkdir(parents=True, exist_ok=True)
        if hasattr(self, "main_cfg"):
            self.main_cfg.save()
        path = _TAB_CONFIGS / f"tab-{uuid.uuid4().hex[:8]}.json"
        source = (
            self.main_cfg.path if hasattr(self, "main_cfg") else APP_ROOT / "config.json"
        )
        shutil.copyfile(source, path)
        return path

    @staticmethod
    def _share_cfg(tab: "MainWindow", cfg: AppConfig, shared: bool = True) -> None:
        tab.cfg = cfg
        tab._shared_cfg_mode = bool(shared)
        try:
            tab._reload_presets()
            tab._update_actions()
            tab._sync_signs_ui()
        except Exception:               # noqa: BLE001 — Visual refresh must not crash.
            pass

    def _set_shared(self, on: bool) -> None:
        self.main_cfg.ui["shared_config"] = bool(on)
        self.main_cfg.save()
        tabs = [self.tabs.widget(i) for i in range(self.tabs.count())]
        if on:
            for tab in tabs:
                tab._shared_cfg_mode = True
                if tab.cfg is not self.main_cfg:
                    self._share_cfg(tab, self.main_cfg, shared=True)
        else:
            kept = False            # The first tab using it keeps main_cfg.
            for tab in tabs:
                tab._shared_cfg_mode = False
                if tab.cfg is not self.main_cfg:
                    continue
                if not kept:
                    kept = True
                    tab.set_episode_signs(tab.episode_signs(), save=False)
                    continue
                path = self._independent_config()
                self._tab_files[id(tab)] = path
                ep_signs = tab.episode_signs()
                self._share_cfg(tab, AppConfig.load(path), shared=False)
                tab.set_episode_signs(ep_signs, save=True)

    @staticmethod
    def _preset_fingerprint(cfg: AppConfig) -> tuple:
        return (
            cfg.data.get("active_preset_id"),
            tuple(
                (
                    p.id,
                    p.name,
                    p.video_width,
                    p.video_height,
                    tuple(
                        (
                            z.id,
                            z.name,
                            z.x,
                            z.y,
                            z.w,
                            z.h,
                            z.color,
                            z.enabled,
                            z.use_global_time,
                        )
                        for z in p.zones
                    ),
                )
                for p in cfg.presets
            ),
        )

    def _on_tab_changed(self, index: int) -> None:
        tab = self.tabs.widget(index)
        if tab is not None and self.shared.isChecked() and tab.cfg is self.main_cfg:
            try:
                sig = self._preset_fingerprint(self.main_cfg)
                if getattr(tab, "_shared_preset_sig", None) == sig:
                    return
                tab._shared_preset_sig = sig
                tab._reload_presets()        # Another tab may have changed zones or presets.
            except Exception:           # noqa: BLE001
                pass

    def open_episodes(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("Open episodes"), "", tr(_VIDEO_FILTER)
        )
        if not paths:
            return
        self.tabs.setUpdatesEnabled(False)
        try:
            for path in paths:
                self._make_tab(path)
        finally:
            self.tabs.setUpdatesEnabled(True)

    def current_tab(self) -> "MainWindow | None":
        return self.tabs.currentWidget()

    def open_settings(self) -> None:
        """Open Settings; with no tab it creates an empty one that closes itself afterwards."""
        tab = self.current_tab()
        if tab is None:
            tab = self._make_tab(None)
            tab._on_settings_closed = lambda t=tab: QTimer.singleShot(
                0, lambda: self._drop_empty_tab(t)
            )
        tab._open_settings()

    def _drop_empty_tab(self, tab: "MainWindow") -> None:
        index = self.tabs.indexOf(tab)
        if index >= 0 and not tab._video_path:
            self.close_tab(index)

    def show_tab(self, tab: "MainWindow") -> None:
        index = self.tabs.indexOf(tab)
        if index >= 0:
            self.tabs.setCurrentIndex(index)

    def tab_name(self, tab: "MainWindow") -> str:
        return (
            Path(tab._video_path).stem
            if tab._video_path
            else self.tabs.tabText(self.tabs.indexOf(tab))
        )

    def _on_video(self, tab: "MainWindow", path: str) -> None:
        self._refresh_tab_title(tab)
        self.tabs.setTabToolTip(self.tabs.indexOf(tab), path)

    def _refresh_tab_title(self, tab: "MainWindow") -> None:
        index = self.tabs.indexOf(tab)
        if index < 0:
            return
        name = (
            Path(tab._video_path).stem
            if tab._video_path
            else trf("Episode {}", index + 1)
        )
        name = name if len(name) <= 28 else name[:26] + "…"
        job = self._job_for(tab)
        mark = {
            WAITING: "⏳ ",
            RUNNING: f"▶ {job.pct}% " if job else "▶ ",
            DONE: "✓ ",
            FAILED: "✗ ",
            CANCELLED: "■ ",
        }.get(job.status if job else "", "")
        self.tabs.setTabText(index, mark + name)

    def close_tab(self, index: int) -> None:
        tab = self.tabs.widget(index)
        if tab is None:
            return
        job = self._job_for(tab)
        if job and job.status == RUNNING:
            if (
                QMessageBox.question(
                    self,
                    tr("Close tab"),
                    tr("This episode is being processed. Stop extraction and close the tab?"),
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        if not tab.close():
            return
        self.jobs = [j for j in self.jobs if j.tab is not tab]
        self.tabs.removeTab(index)
        path = self._tab_files.pop(id(tab), None)
        if path:
            Path(path).unlink(missing_ok=True)
        tab.deleteLater()
        self._update_empty()
        self._update_queue_button()
        self._pump()

    # ── Queue ────────────────────────────────────────────────────────────────
    def _job_for(self, tab: "MainWindow") -> Job | None:
        active = [j for j in self.jobs if j.tab is tab and j.status in (WAITING, RUNNING)]
        if active:
            return active[0]
        done = [j for j in self.jobs if j.tab is tab]
        return done[-1] if done else None

    # Lightweight stages allow the next queued episode to start (up to MAX_PARALLEL).
    LIGHT_PHASES = ("lens", "cleanup", "gemini", "grouping")
    MAX_PARALLEL = 3

    def _heavy(self, job: Job) -> bool:
        return job.status == RUNNING and job.phase not in self.LIGHT_PHASES

    def _extracting(self) -> "MainWindow | None":
        """Return the tab extracting on CPU/GPU; Lens stages do not count."""
        light = {
            id(j.tab)
            for j in self.jobs
            if j.status == RUNNING and j.phase in self.LIGHT_PHASES
        }
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            worker = getattr(tab, "_worker", None)
            if (
                worker is not None
                and worker.isRunning()
                and type(worker).__name__ == "ExtractWorker"
                and id(tab) not in light
            ):
                return tab
        return None

    def _gate(self, tab: "MainWindow") -> bool:
        """Put a tab's manual start first in the queue and start it when possible."""
        if self._launching:
            return True
        problem = self._check(tab)
        if problem:
            QMessageBox.information(self, tr("Production queue"), problem)
            return False
        self.jobs = [j for j in self.jobs if not (j.tab is tab and j.status == WAITING)]
        first_waiting = next(
            (i for i, j in enumerate(self.jobs) if j.status == WAITING), len(self.jobs)
        )
        job = Job(tab)
        job.manual = True
        self.jobs.insert(first_waiting, job)
        self._refresh_tab_title(tab)
        self._update_queue_button()
        self._pump(force=True)       # Manual start overrides a paused queue.
        if job.status == WAITING:
            QMessageBox.information(
                self,
                tr("Production queue"),
                tr(
                    "Another episode is being extracted. This one moved to the front of "
                    "the queue and will start when a slot is available."
                ),
            )
        return False

    def enqueue(self, tab: "MainWindow | None", quiet: bool = False) -> None:
        if tab is None:
            return
        if any(j.tab is tab and j.status in (WAITING, RUNNING) for j in self.jobs):
            if not quiet:
                QMessageBox.information(
                    self,
                    tr("Production queue"),
                    tr("This episode is already in the queue."),
                )
            return
        problem = self._check(tab)
        if problem:
            QMessageBox.information(self, tr("Production queue"), problem)
            return
        self.jobs.append(Job(tab))
        self._refresh_tab_title(tab)
        self._update_queue_button()
        QTimer.singleShot(0, self._pump)

    def enqueue_all(self) -> None:
        skipped = []
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if any(j.tab is tab and j.status in (WAITING, RUNNING) for j in self.jobs):
                continue
            problem = self._check(tab)
            if problem:
                skipped.append(f"{self.tab_name(tab)}: {problem}")
                continue
            self.jobs.append(Job(tab))
            self._refresh_tab_title(tab)
        self._update_queue_button()
        if skipped:
            QMessageBox.information(
                self, tr("Production queue"), tr("Not added:\n\n") + "\n".join(skipped)
            )
        QTimer.singleShot(0, self._pump)

    @staticmethod
    def _check(tab: "MainWindow") -> str:
        if not tab._video_path:
            return tr("Open a video first.")
        preset = tab.cfg.active_preset()
        signs_on = bool(tab.episode_signs().get("enabled"))
        if (preset is None or not preset.enabled_zones()) and not signs_on:
            return tr("Define at least one active zone (or enable Signs) before extracting.")
        return ""

    def move_job(self, row: int, delta: int) -> int | None:
        new = row + delta
        if not (0 <= row < len(self.jobs) and 0 <= new < len(self.jobs)):
            return None
        self.jobs[row], self.jobs[new] = self.jobs[new], self.jobs[row]
        return new

    def remove_job(self, row: int) -> None:
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        if job.status == RUNNING:
            if (
                QMessageBox.question(
                    self,
                    tr("Production queue"),
                    tr("This episode is being processed. Stop extraction?"),
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
            job.tab._stop_extraction()
            return
        self.jobs.pop(row)
        self._refresh_tab_title(job.tab)
        self._update_queue_button()

    def clear_finished(self) -> None:
        finished = [j for j in self.jobs if j.status not in (WAITING, RUNNING)]
        self.jobs = [j for j in self.jobs if j.status in (WAITING, RUNNING)]
        for j in finished:
            self._refresh_tab_title(j.tab)
        self._update_queue_button()

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self._update_queue_button()
        if not self.paused:
            self._pump()

    def _pump(self, force: bool = False) -> None:
        """Start the next queued episode when CPU/GPU extraction is free."""
        running = [j for j in self.jobs if j.status == RUNNING]
        if (
            (self.paused and not force)
            or any(self._heavy(j) for j in running)
            or len(running) >= self.MAX_PARALLEL
            or self._extracting() is not None
        ):
            return
        job = next((j for j in self.jobs if j.status == WAITING), None)
        if job is None:
            return
        problem = self._check(job.tab)
        if problem or job.tab._busy():
            job.status, job.detail = (
                FAILED,
                problem or tr("The tab was busy opening the video."),
            )
            self._refresh_tab_title(job.tab)
            QTimer.singleShot(0, self._pump)
            return
        job.status, job.started, job.pct, job.phase = RUNNING, time.time(), 0, ""
        # Manual starts show their completion summary; queued starts do not.
        job.tab.queue_mode = not getattr(job, "manual", False)
        self._launching = True
        try:
            job.tab._start_extraction()
        finally:
            self._launching = False
        if not job.tab._busy():
            job.status, job.detail = FAILED, tr("Could not start the extraction.")
            job.tab.queue_mode = False
            QTimer.singleShot(0, self._pump)
        self._refresh_tab_title(job.tab)
        self._update_queue_button()

    def _on_progress(self, tab: "MainWindow", pct: int, phase: str) -> None:
        job = self._job_for(tab)
        if job is not None and job.status == RUNNING:
            was_light = job.phase in self.LIGHT_PHASES
            job.pct, job.phase = pct, phase
            self._refresh_tab_title(tab)
            if phase in self.LIGHT_PHASES and not was_light:
                QTimer.singleShot(0, self._pump)     # Next episode can start.

    def _on_ended(self, tab: "MainWindow", status: str) -> None:
        job = self._job_for(tab)
        if job is None or job.status != RUNNING:
            return
        job.ended = time.time()
        if status == "ok":
            job.status, job.pct = DONE, 100
            job.detail = (getattr(tab, "_last_summary", None) or {}).get("status", "")
        elif status == "cancelled":
            job.status = CANCELLED
        else:
            job.status, job.detail = FAILED, status.removeprefix("failed: ")
        tab.queue_mode = False
        self._refresh_tab_title(tab)
        self._update_queue_button()
        QTimer.singleShot(1500, self._pump)
        if self._queue_window is not None:
            self._queue_window.refresh()

    def _update_queue_button(self) -> None:
        waiting = sum(j.status == WAITING for j in self.jobs)
        running = sum(j.status == RUNNING for j in self.jobs)
        label = tr("Production queue")
        if waiting or running:
            label += f" ({waiting + running})"
        if self.paused:
            label += " ⏸"
        self.queue_btn.setText(label)

    def show_queue(self) -> None:
        if self._queue_window is None:
            self._queue_window = QueueWindow(self)
        self._queue_window.refresh()
        self._queue_window.show()
        self._queue_window.raise_()
        self._queue_window.activateWindow()

    # ── Window ───────────────────────────────────────────────────────────────
    def _restore_geometry(self) -> None:
        geo = self.main_cfg.ui.get("window")
        if isinstance(geo, list) and len(geo) == 4:
            try:
                self.setGeometry(*(int(v) for v in geo))
            except (TypeError, ValueError):
                pass

    def closeEvent(self, event) -> None:
        if any(j.status == RUNNING for j in self.jobs) or any(
            j.status == WAITING for j in self.jobs
        ):
            if (
                QMessageBox.question(
                    self,
                    tr("Exit"),
                    tr("Episodes are queued or being processed. Stop everything and exit?"),
                )
                != QMessageBox.StandardButton.Yes
            ):
                event.ignore()
                return
            self.paused = True
            for job in self.jobs:
                if job.status == WAITING:
                    job.status = CANCELLED
            # Stop extraction here so the tab does not prompt again.
            busy = self._extracting()
            if busy is not None and busy._worker is not None:
                busy._worker.cancel()
                busy._worker.wait(8000)
        for i in reversed(range(self.tabs.count())):
            tab = self.tabs.widget(i)
            if not tab.close():
                event.ignore()
                return
        geo = self.geometry()
        self.main_cfg.ui["window"] = [geo.x(), geo.y(), geo.width(), geo.height()]
        try:
            self.main_cfg.save()
        except Exception:               # noqa: BLE001
            pass
        for path in self._tab_files.values():
            Path(path).unlink(missing_ok=True)
        if self._queue_window is not None:
            self._queue_window.close()
        super().closeEvent(event)
