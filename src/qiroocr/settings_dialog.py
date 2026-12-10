"""Global settings: extraction, output, visual validation, and Google Lens."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import available_languages, relaunch, tr, trf
from qiroocr.theme import STYLESHEET, ensure_app_stylesheet

# Relevant PaddleOCR languages; 'ch' also recognizes Latin text.
_LANGS = [
    ("ch", "Chinese (also reads Latin script)"),
    ("en", "English"),
    ("japan", "Japanese"),
    ("korean", "Korean"),
    ("chinese_cht", "Traditional Chinese"),
    ("ru", "Russian"),
    ("fr", "French"),
    ("german", "German"),
    ("es", "Spanish"),
]

_DEVICES = [
    ("auto", "Automatic"),
    ("gpu", "GPU"),
    ("cpu", "CPU"),
]

_VALIDATION_DEFAULTS = {
    "enabled": True,
    "backend": "qirojudge",
    "url": "http://127.0.0.1:8000",
    "model": "0.8b",
    "quantization": "Q8_0",
    "timeout_s": 90,
    "auto_correct": True,
    "on_failure": "pause",
    "auto_start": True,
}


_EXPLANATIONS = {
    "_lang": "Sets the video language; change it to read another language.",
    "_engine": "Chooses how to read text; use the fast option if QiroJudge Vision and Google Lens are ready.",
    "_device": "Chooses where to decode the video; use Automatic if unsure what your system supports.",
    "_perf_profile": "Adapts batches, threads, and parallelism to your PC, GPU (NVIDIA/AMD/Intel), or laptop.",
    "_ocr_models": "Automatic uses fast models on CPU and accurate ones on GPU; change it only to compare.",
    "_ocr_accel": "Automatic tests the graphics card and the processor at startup and uses the faster one.",
    "_val_on": "Checks text with visual validation (QiroJudge Vision); enable to review recognition errors.",
    "_val_quant": "QiroJudge Vision (ONNX) is the lightweight primary validator; OneJev and Gemini remain available as alternatives.",
    "_lens_on": "Sends crops to Google to recheck uncertain text; enable if local recognition fails.",
    "_write_ass": "Saves styled subtitles; enable to preserve their appearance.",
    "_write_srt": "Saves plain-text subtitles; enable for standard players.",
    "_same_dir": "Saves beside the video; disable to choose another folder.",
    "_out_dir": "Chooses where to save subtitles when saving separately from the video.",
    "_ui_lang": "Changes the menu language. The app reopens on its own to apply it.",
    "_fast_split": "Looks for small changes in a phrase; enable if words are missed.",
    "_conf": "Discards low-confidence results; decrease if readable lines are missed.",
    "_sim": "Determines when a phrase changes; increase if different phrases are merged.",
    "_merge": "Merges nearly identical phrases; increase if different texts are merged.",
    "_skip": "Skips video frames; increase for faster processing if there are no brief phrases.",
    "_sim_img": "Avoids rereading similar images; decrease if small changes are missed.",
    "_sim_px": "Sets how much a pixel must change; decrease if changes are missed.",
    "_bright_on": "Looks for bright letters; enable for white text on busy backgrounds.",
    "_bright": "Sets the brightness threshold for text; decrease if letters disappear.",
    "_autosave": "Saves progress; enable to recover interrupted work.",
    "_autosave_every": "Sets the save interval; decrease to reduce lost progress.",
    "_keep_sessions": "Limits saved sessions; increase to recover older work.",
    "_autosave_files": "Writes partial subtitles; enable to view them before processing finishes.",
    "_lens_conf": "Chooses which results to review; increase to review more lines.",
    "_lens_max": "Limits Google requests; increase if uncertain results remain unreviewed.",
    "_lens_delay": "Spaces out Google requests; increase if requests are rejected.",
    "_lens_lang": "Sets the language Google should read; change it for another language.",
    "_lens_tight": "Zooms in on the text; enable if the text is small.",
    "_lens_pad": "Adds space around letters; increase if edges are cut off.",
    "_lens_minh": "Enlarges small letters; increase if they are hard to read.",
    "_lens_retries": "Retries failed requests; increase if the connection drops.",
    "_lens_retry_delay": "Waits before retrying; increase if Google is busy.",
    "_lens_abort": "Stops the review after repeated failures; increase if the connection is unstable.",
    "_lens_timeout": "Limits the wait for Google; increase if responses are slow.",
    "_val_url": "Sets the external server URL (OneJev or custom server).",
    "_val_language_check": "Checks that the script matches; enable if unusual characters appear.",
    "_val_languages": "Chooses allowed languages; change to match the video.",
    "_val_quarantine": "Sets aside letters not supported by the image; enable if false text appears.",
    "_val_simple2": "Checks two frames for simple phrases; enable for faster processing.",
    "_val_skip_conf": "Skips reviewing high-confidence results; enable for faster processing.",
    "_val_mode": "Selective mode checks only uncertain cases; tests produced the same results in less time.",
    "_val_timeout": "Limits the wait for the validation server; increase if your system responds slowly.",
    "_val_correct": "Applies visual validation corrections; disable to review them manually.",
    "_val_failure": "Chooses what to do if visual validation fails; use Pause to investigate.",
    "_val_autostart": "Starts the local server when extracting; enable if you do not start it yourself.",
    "_clean_on": "Checks for letters from other languages when finished; enable if unusual results appear.",
    "_clean_lang": "Sets the expected language; change it if the video mixes languages.",
    "_clean_ratio": "Sets how many foreign letters trigger a review; increase if correct phrases are flagged.",
    "_clean_verify": "Requests another reading before setting text aside; enable to check uncertain results.",
    "_clean_max": "Limits language checks; increase if uncertain results remain.",
    "_group_on": "Looks for fragments of the same phrase; enable if lines are split.",
    "_group_auto": "Automatically merges obvious matches; disable to review each merge.",
    "_group_stable": "Checks the video before merging dialogue; enable if phrases are split.",
    "_group_suggest": "Shows possible merges; enable to decide uncertain matches manually.",
    "_group_gap": "Limits the gap between fragments; decrease if different phrases are merged.",
    "_group_span": "Limits how long merged text can last; decrease if too much text is merged.",
    "_group_short": "Defines what counts as a short text fragment; increase if fragments remain unmerged.",
}


class SettingsPage(QWidget):
    saved = Signal()
    cancelled = Signal()

    def __init__(self, cfg, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle(tr("Settings"))
        ensure_app_stylesheet(self)
        self._test_worker = None
        self._onejev_worker = None
        self._gpu_worker = None
        self._built_tabs: set[int] = set()
        self._tab_builders = {}
        self._field_hints: dict[int, tuple[QFormLayout, QLabel]] = {}
        self._build()
        self._load_tab(0)

    def _ensure_all_tabs(self) -> None:
        for idx in sorted(self._tab_builders):
            self._ensure_tab(idx)

    def reload_from_cfg(self, cfg) -> None:
        """Reload only already-built tabs without rebuilding widgets."""
        self.cfg = cfg
        for idx in sorted(self._built_tabs):
            self._load_tab(idx)

    def _defer_close(self, action):
        active = [w for w in (self._test_worker, self._onejev_worker, self._gpu_worker) if w and w.isRunning()]
        if not active:
            return False
        for worker in active:
            worker.requestInterruption()
        QTimer.singleShot(100, lambda: self._save() if action == "save" else self.reject())
        return True

    def reject(self):
        if not self._defer_close("reject"):
            self.cancelled.emit()

    def closeEvent(self, event):
        if self._defer_close("reject"):
            event.ignore()
        else:
            super().closeEvent(event)

    def _attach_hints(self, root_widget: QWidget) -> None:
        """Insert explanations below each row that has registered help text."""
        controls = (QCheckBox, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit)
        known = {id(val): key for key, val in vars(self).items() if isinstance(val, controls)}
        for form in root_widget.findChildren(QFormLayout):
            for row in reversed(range(form.rowCount())):
                widgets = []
                item = form.itemAt(row, QFormLayout.ItemRole.FieldRole) or form.itemAt(row, QFormLayout.ItemRole.SpanningRole)
                if item:
                    w = item.widget()
                    if w is not None:
                        widgets.append(w)
                        widgets.extend(w.findChildren(QWidget))
                    elif item.layout() is not None:
                        lay_item = item.layout()
                        widgets.extend(
                            lay_item.itemAt(i).widget()
                            for i in range(lay_item.count())
                            if lay_item.itemAt(i).widget()
                        )
                texts = [
                    tr(_EXPLANATIONS[known[id(c)]])
                    for c in widgets
                    if id(c) in known and known[id(c)] in _EXPLANATIONS
                ]
                if texts:
                    hint = QLabel(" ".join(dict.fromkeys(texts)))
                    hint.setObjectName("Hint")
                    hint.setWordWrap(True)
                    form.insertRow(row + 1, hint)
                    for c in widgets:
                        if id(c) in known and known[id(c)] in _EXPLANATIONS:
                            self._field_hints[id(c)] = (form, hint)

    def _on_tab_selected(self, index: int) -> None:
        if index >= 0:
            self._ensure_tab(index)
            self._stack.setCurrentIndex(index)

    def _ensure_tab(self, index: int) -> None:
        if index in self._built_tabs or index not in self._tab_builders:
            return
        self._built_tabs.add(index)
        page = self._tab_builders[index]()
        self._attach_hints(page)
        scroll = self._stack.widget(index)
        if isinstance(scroll, QScrollArea):
            scroll.setWidget(page)
        self._load_tab(index)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        nav = QListWidget()
        nav.setObjectName("SettingsNav")
        nav.setFixedWidth(150)
        nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        stack = QStackedWidget()

        general = self._tab_general()
        self._attach_hints(general)
        self._built_tabs.add(0)

        self._tab_builders = {
            1: self._tab_extraction,
            2: self._tab_validation,
            3: self._tab_lens,
            4: self._tab_output,
            5: self._tab_extra,
        }
        sections = [
            (tr("General"), general),
            (tr("Extraction"), None),
            (tr("Visual validation"), None),
            (tr("Lens and Gemini"), None),
            (tr("Output"), None),
            (tr("Advanced"), None),
        ]
        for title, page in sections:
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            if page is not None:
                scroll.setWidget(page)
            stack.addWidget(scroll)
            nav.addItem(title)
        self._nav = nav
        self._stack = stack
        nav.currentRowChanged.connect(self._on_tab_selected)
        nav.setCurrentRow(0)
        split = QHBoxLayout()
        split.addWidget(nav)
        split.addWidget(stack, 1)
        root.addLayout(split, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText(tr("Save"))
        buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("Primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _tab_general(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        basic = QGroupBox(tr("Basic"))
        form = QFormLayout(basic)

        self._lang = QComboBox()
        for code, label in _LANGS:
            self._lang.addItem(f"{tr(label)}  ({code})", code)
        self._lang.setToolTip(tr("Default language. Each zone can have its own."))
        form.addRow(tr("Language:"), self._lang)

        self._engine = QComboBox()
        self._engine.addItem(tr("Complete engine"), "paddle")
        self._engine.addItem(tr("Fast (QiroJudge Vision + Google Lens)"), "fast")
        self._engine.setToolTip(
            tr(
                "How subtitles in the zones are read.\n"
                "Complete engine: frame-by-frame extraction (ONNX/Paddle) + visual validation.\n"
                "Fast: text mask + Google Lens + QiroJudge Vision to decide changes and quality."
            )
        )
        form.addRow(tr("Engine:"), self._engine)

        # Keep hidden: legacy code and tests read _gpu / use_gpu.
        self._gpu = QCheckBox(tr("Use GPU (requires paddlepaddle-gpu)"), page)
        self._gpu.hide()

        self._device = QComboBox()
        for code, label in _DEVICES:
            self._device.addItem(f"{tr(label)}  ({code})", code)
        self._device.setToolTip(
            tr(
                "Where Complete engine runs. Automatic tries GPU and falls back to CPU if "
                "kernels are unavailable; GPU requires GPU support; CPU avoids it."
            )
        )
        self._device.setAccessibleName(tr("OCR device"))
        self._device.setAccessibleDescription(tr("Select Automatic, GPU, or CPU for the OCR engine"))
        self._device.currentIndexChanged.connect(self._sync_gpu_checkbox)
        form.addRow(tr("Device:"), self._device)

        self._perf_profile = QComboBox()
        self._perf_profile.addItem(tr("Automatic (adapted to hardware)"), "auto")
        self._perf_profile.addItem(tr("Maximum performance (PC / dedicated GPU)"), "max")
        self._perf_profile.addItem(tr("Balanced (mid-range PC / integrated GPU)"), "balanced")
        self._perf_profile.addItem(tr("Laptop / quiet (low power)"), "laptop")
        self._perf_profile.setToolTip(
            tr("Automatically adjusts batch sizes, CPU threads, and parallel streams for your system.")
        )
        self._perf_profile.setAccessibleName(tr("Performance profile"))
        self._perf_profile.setAccessibleDescription(tr("Adjusts performance for GPU PC, CPU, or laptop"))
        form.addRow(tr("Performance:"), self._perf_profile)

        diag = QWidget()
        drow = QHBoxLayout(diag)
        drow.setContentsMargins(0, 0, 0, 0)
        drow.setSpacing(6)
        self._gpu_btn = QPushButton(tr("Diagnose GPU"))
        self._gpu_btn.setToolTip(
            tr("Checks the actual device in a background thread without freezing this window.")
        )
        self._gpu_btn.setAccessibleName(tr("Diagnose hardware and GPU"))
        self._gpu_btn.clicked.connect(self._diagnose_gpu)
        self._gpu_lbl = QLabel("")
        self._gpu_lbl.setObjectName("Hint")
        self._gpu_lbl.setWordWrap(True)
        drow.addWidget(self._gpu_btn)
        drow.addWidget(self._gpu_lbl, 1)
        form.addRow(tr("Status:"), diag)

        self._ui_lang = QComboBox()
        # Language names are shown in their own language and are never translated.
        for code, label in available_languages():
            self._ui_lang.addItem(label, code)
        self._ui_lang.setToolTip(
            tr("Language of menus, buttons and messages. The app reopens in the selected language when you save.")
        )
        form.addRow(tr("Interface language:"), self._ui_lang)

        lay.addWidget(basic)
        lay.addStretch()
        return page

    def _tab_extraction(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)

        g_ocr = QGroupBox(tr("OCR"))
        form = QFormLayout(g_ocr)

        self._fast_split = QCheckBox(tr("Detect small text changes"))
        self._fast_split.setToolTip(
            tr('Fast engine only: detects nearly identical consecutive lines (e.g. "炸啊" → "炖啊").')
        )
        form.addRow("", self._fast_split)

        self._conf = QSpinBox()
        self._conf.setRange(0, 100)
        self._conf.setSuffix(" %")
        self._conf.setToolTip(
            tr("Words recognized by OCR below this confidence threshold are discarded.")
        )
        form.addRow(tr("Minimum confidence:"), self._conf)

        self._sim = QSpinBox()
        self._sim.setRange(0, 100)
        self._sim.setSuffix(" %")
        self._sim.setToolTip(
            tr("Similarity threshold at which two frames are considered the same subtitle line.")
        )
        form.addRow(tr("Image similarity:"), self._sim)

        self._merge = QDoubleSpinBox()
        self._merge.setRange(0.0, 1.0)
        self._merge.setSingleStep(0.05)
        self._merge.setDecimals(2)
        self._merge.setToolTip(tr("Final merge of consecutive, nearly identical lines."))
        form.addRow(tr("Merge duplicates:"), self._merge)

        self._ocr_models = QComboBox()
        self._ocr_models.addItem(tr("Automatic (fast on CPU, accurate on GPU)"), "auto")
        self._ocr_models.addItem(tr("Accurate (server)"), "server")
        self._ocr_models.addItem(tr("Fast (light detector, ~14× faster on CPU)"), "mobile")
        self._ocr_models.setToolTip(
            tr(
                "Complete engine models. On CPU, fast models make episode extraction practical; "
                "Google Lens and visual validation correct their less accurate readings."
            )
        )
        self._ocr_models.setAccessibleName(tr("OCR models"))
        form.addRow(tr("OCR models:"), self._ocr_models)

        self._ocr_accel = QComboBox()
        self._ocr_accel.addItem(tr("Automatic (DirectML if the graphics card is faster than the processor)"), "auto")
        self._ocr_accel.addItem(tr("Graphics card (DirectML: AMD, Intel or NVIDIA)"), "dml")
        self._ocr_accel.addItem(tr("Processor (ONNX Runtime)"), "cpu")
        self._ocr_accel.addItem(tr("PaddleOCR (slower; only to compare)"), "paddle")
        self._ocr_accel.setToolTip(
            tr(
                "Engine for the fast models. ONNX Runtime reads as accurately as PaddleOCR about 4 "
                "times faster on the processor, and with DirectML it uses the graphics card even if "
                "it is not NVIDIA."
            )
        )
        self._ocr_accel.setAccessibleName(tr("Fast OCR acceleration"))
        form.addRow(tr("Fast OCR acceleration:"), self._ocr_accel)

        # OCR status and performance profile live in General (tab 0).
        lay.addWidget(g_ocr)

        g_speed = QGroupBox(tr("Speed"))
        sform = QFormLayout(g_speed)
        self._skip = QSpinBox()
        self._skip.setRange(0, 60)
        self._skip.setToolTip(
            tr(
                "0 analyzes all frames (maximum timing accuracy). Higher values are faster but may "
                "truncate short lines."
            )
        )
        sform.addRow(tr("Frames to skip:"), self._skip)

        self._sim_img = QSpinBox()
        self._sim_img.setRange(0, 100000)
        self._sim_img.setToolTip(
            tr("Pixels that must change from the previous frame to run OCR again. 0 disables this.")
        )
        sform.addRow(tr("Minimum image change:"), self._sim_img)

        self._sim_px = QSpinBox()
        self._sim_px.setRange(0, 255)
        sform.addRow(tr("Minimum change per pixel:"), self._sim_px)

        bright = QHBoxLayout()
        self._bright_on = QCheckBox(tr("Filter by brightness"))
        self._bright_on.toggled.connect(lambda on: self._bright.setEnabled(on))
        self._bright = QSpinBox()
        self._bright.setRange(0, 255)
        bright.addWidget(self._bright_on)
        bright.addWidget(self._bright, 1)
        sform.addRow(tr("Clear text:"), bright)
        note = QLabel(
            tr(
                "The brightness filter helps with white subtitles over a busy background; it can "
                "interfere with colored text."
            )
        )
        note.setObjectName("Hint")
        note.setWordWrap(True)
        sform.addRow(note)
        lay.addWidget(g_speed)
        lay.addStretch()
        return page

    # ── Tab: output ──────────────────────────────────────────────────────────
    def _tab_output(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)

        g_files = QGroupBox(tr("Generated files"))
        form = QFormLayout(g_files)
        self._write_ass = QCheckBox(tr("Styled .ASS"))
        self._write_srt = QCheckBox(tr("Plain text .SRT"))
        form.addRow(self._write_ass)
        form.addRow(self._write_srt)
        self._sign_format = QComboBox()
        self._sign_format.addItem(
            tr("Simple: one line, {\\an1}/{\\an2}; {\\pos} only when they overlap in time"),
            "simple",
        )
        self._sign_format.addItem(
            tr("Exact position: {\\pos}, rotation and size measured by the OCR"),
            "exact",
        )
        self._sign_format.setToolTip(
            tr(
                'How signs are written to the .ass file. In "Simple", a card\'s descriptions follow '
                "\\N at the size below."
            )
        )
        form.addRow(tr("Signs:"), self._sign_format)
        self._sign_desc_fs = QSpinBox()
        self._sign_desc_fs.setRange(8, 200)
        self._sign_desc_fs.setPrefix("\\fs")
        form.addRow(tr("Description size:"), self._sign_desc_fs)
        lay.addWidget(g_files)

        g_dir = QGroupBox(tr("Save location"))
        dform = QFormLayout(g_dir)
        self._same_dir = QCheckBox(tr("Next to the video"))
        self._same_dir.toggled.connect(self._toggle_dir)
        dform.addRow(self._same_dir)

        row = QHBoxLayout()
        self._out_dir = QLineEdit()
        self._out_dir.setPlaceholderText(tr("Output folder"))
        self._browse = QPushButton(tr("Choose…"))
        self._browse.clicked.connect(self._pick_dir)
        row.addWidget(self._out_dir, 1)
        row.addWidget(self._browse)
        dform.addRow(tr("Folder:"), row)
        lay.addWidget(g_dir)

        g_auto = QGroupBox(tr("Autosave"))
        aform = QFormLayout(g_auto)
        anote = QLabel(
            tr("Progress is saved as you work; you can recover it when you open the video.")
        )
        anote.setObjectName("Hint")
        anote.setWordWrap(True)
        aform.addRow(anote)

        self._autosave = QCheckBox(tr("Save session automatically"))
        self._autosave.toggled.connect(self._toggle_autosave)
        aform.addRow(self._autosave)

        self._autosave_every = QSpinBox()
        self._autosave_every.setRange(5, 600)
        self._autosave_every.setSuffix(" s")
        self._autosave_every.setToolTip(
            tr(
                "How often to save during OCR. Lower values lose less progress if interrupted; "
                "higher values write less often."
            )
        )
        aform.addRow(tr("Save every:"), self._autosave_every)

        self._keep_sessions = QSpinBox()
        self._keep_sessions.setRange(1, 200)
        self._keep_sessions.setToolTip(
            tr("Number of sessions to keep; older ones are deleted automatically.")
        )
        aform.addRow(tr("Keep:"), self._keep_sessions)

        self._autosave_files = QCheckBox(tr("Also write the partial .ass/.srt file"))
        self._autosave_files.setToolTip(
            tr(
                "Keeps a usable file available at all times, but it remains incomplete until "
                "extraction finishes."
            )
        )
        aform.addRow(self._autosave_files)
        lay.addWidget(g_auto)
        lay.addStretch()
        return page

    # ── Tab: Google Lens ─────────────────────────────────────────────────────
    def _tab_lens(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)

        intro = QLabel(tr("Google Lens receives text crops to review uncertain results."))
        intro.setObjectName("Hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        g = QGroupBox(tr("Lens review"))
        form = QFormLayout(g)
        self._lens_on = QCheckBox(tr("Use Google Lens"))
        self._lens_on.toggled.connect(self._toggle_lens)
        form.addRow(self._lens_on)

        self._lens_conf = QSpinBox()
        self._lens_conf.setRange(0, 100)
        self._lens_conf.setSuffix(" %")
        self._lens_conf.setToolTip(
            tr(
                "Lines below this confidence threshold are reread with Lens. At 100, all lines are "
                "reread."
            )
        )
        form.addRow(tr("Reread below:"), self._lens_conf)

        self._lens_max = QSpinBox()
        self._lens_max.setRange(1, 100000)
        self._lens_max.setToolTip(tr("Maximum calls per extraction to avoid overusing the service."))
        form.addRow(tr("Maximum calls:"), self._lens_max)

        self._lens_delay = QSpinBox()
        self._lens_delay.setRange(0, 10000)
        self._lens_delay.setSuffix(" ms")
        form.addRow(tr("Pause between calls:"), self._lens_delay)

        self._lens_lang = QLineEdit()
        self._lens_lang.setPlaceholderText(tr("zh, en, ja…"))
        form.addRow(tr("Language for Lens:"), self._lens_lang)
        lay.addWidget(g)

        g_crop = QGroupBox(tr("Crop sent"))
        cform = QFormLayout(g_crop)
        self._lens_tight = QCheckBox(tr("Fit to text and enlarge if small"))
        self._lens_tight.setToolTip(
            tr(
                "Crops tightly around detected letters and enlarges the image: this greatly improves "
                "accuracy."
            )
        )
        cform.addRow(self._lens_tight)

        self._lens_pad = QSpinBox()
        self._lens_pad.setRange(0, 200)
        self._lens_pad.setSuffix(" px")
        cform.addRow(tr("Surrounding margin:"), self._lens_pad)

        self._lens_minh = QSpinBox()
        self._lens_minh.setRange(0, 2000)
        self._lens_minh.setSuffix(" px")
        cform.addRow(tr("Minimum height:"), self._lens_minh)
        lay.addWidget(g_crop)

        g_retry = QGroupBox(tr("If Lens fails"))
        rform = QFormLayout(g_retry)
        rnote = QLabel(tr("Failed requests can be retried without rereading the video."))
        rnote.setObjectName("Hint")
        rnote.setWordWrap(True)
        rform.addRow(rnote)

        self._lens_retries = QSpinBox()
        self._lens_retries.setRange(0, 10)
        self._lens_retries.setToolTip(tr("Extra attempts per call. 0 means giving up after the first error."))
        rform.addRow(tr("Retries per line:"), self._lens_retries)

        self._lens_retry_delay = QSpinBox()
        self._lens_retry_delay.setRange(0, 60000)
        self._lens_retry_delay.setSingleStep(250)
        self._lens_retry_delay.setSuffix(" ms")
        self._lens_retry_delay.setToolTip(
            tr(
                "The wait before retrying increases with each attempt to avoid repeatedly calling an "
                "overloaded service."
            )
        )
        rform.addRow(tr("Wait between retries:"), self._lens_retry_delay)

        self._lens_abort = QSpinBox()
        self._lens_abort.setRange(1, 100)
        self._lens_abort.setToolTip(
            tr(
                "Consecutive failures (after all retries are exhausted) before abandoning the pass. "
                "Remaining lines are marked as pending."
            )
        )
        rform.addRow(tr("Give up after:"), self._lens_abort)

        self._lens_timeout = QSpinBox()
        self._lens_timeout.setRange(5, 600)
        self._lens_timeout.setSuffix(" s")
        self._lens_timeout.setToolTip(tr("Maximum time to wait for a response."))
        rform.addRow(tr("Timeout:"), self._lens_timeout)
        lay.addWidget(g_retry)

        # Final Gemini review covers text and signs, never timings.
        g_gem = QGroupBox(tr("Gemini (final review)"))
        gform = QFormLayout(g_gem)
        gnote = QLabel(
            tr(
                "At the end of extraction, Gemini reviews the text of every line and looks for "
                "missing signs. It does not change line timing: new signs are timed using OCR. Crops "
                "and the video (only the configured range) are sent to Google using your key "
                "(charges may apply)."
            )
        )
        gnote.setObjectName("Hint")
        gnote.setWordWrap(True)
        gform.addRow(gnote)
        self._gem_on = QCheckBox(tr("Use Gemini"))
        gform.addRow(self._gem_on)
        self._gem_key = QLineEdit()
        self._gem_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._gem_key.setPlaceholderText(tr("Google AI Studio key"))
        self._gem_key.setToolTip(
            tr("Stored encrypted under your Windows user account (DPAPI), outside config.json.")
        )
        gform.addRow(tr("API key:"), self._gem_key)
        self._gem_key_lbl = QLabel("")
        self._gem_key_lbl.setObjectName("Hint")
        self._gem_key_lbl.setWordWrap(True)
        gform.addRow(self._gem_key_lbl)
        from qiroocr.gemini.client import MODELS
        self._gem_model = QComboBox()
        self._gem_model.setEditable(True)
        self._gem_model.addItems(MODELS)
        gform.addRow(tr("Model:"), self._gem_model)
        self._gem_text = QCheckBox(tr("Fix errors in the dialogue text"))
        gform.addRow(self._gem_text)
        self._gem_signs = QCheckBox(tr("Add missing signs"))
        gform.addRow(self._gem_signs)
        self._gem_source = QComboBox()
        self._gem_source.addItem(tr("Video (uploaded when extraction starts)"), "video")
        self._gem_source.addItem(tr("Single frames (every 2 s)"), "frames")
        self._gem_source.setToolTip(
            tr("Video: only the configured range is uploaded, without audio, while OCR runs.")
        )
        gform.addRow(tr("Look for signs in:"), self._gem_source)
        self._gem_fps = QDoubleSpinBox()
        self._gem_fps.setRange(0.5, 10.0)
        self._gem_fps.setSingleStep(0.5)
        self._gem_fps.setDecimals(1)
        self._gem_fps.setSuffix(" fps")
        self._gem_fps.setToolTip(
            tr("Frames per second of video sent to Gemini. More fps = greater accuracy and more tokens.")
        )
        gform.addRow(tr("Video frame rate:"), self._gem_fps)
        self._gem_range = QComboBox()
        self._gem_range.addItem(tr("Same ranges as extraction"), "extraction")
        self._gem_range.addItem(tr("Whole video (including opening and ending)"), "all")
        self._gem_range.addItem(tr("Specific ranges…"), "custom")
        self._gem_range.setToolTip(
            tr("Part of the video where Gemini looks for signs. It does not change what OCR reads.")
        )
        gform.addRow(tr("Part of the video:"), self._gem_range)
        self._gem_ranges = QLineEdit()
        self._gem_ranges.setPlaceholderText(
            tr("00:00-02:30, 31:40-34:26  (leave end empty = until the end)")
        )
        self._gem_ranges.setToolTip(tr("Comma-separated ranges, in MM:SS or H:MM:SS."))
        gform.addRow(tr("Ranges:"), self._gem_ranges)
        self._gem_range.currentIndexChanged.connect(lambda *_: self._toggle_gemini(self._gem_on.isChecked()))
        self._gem_ass = QCheckBox(tr("Also save what Gemini detected, with its timing (.gemini.ass)"))
        gform.addRow(self._gem_ass)
        self._gem_source.currentIndexChanged.connect(lambda *_: self._toggle_gemini(self._gem_on.isChecked()))
        self._gem_all = QCheckBox(tr("Apply text corrections even if no other reading agrees"))
        self._gem_all.setToolTip(
            tr(
                "Off (recommended): a correction is applied only if it matches Complete engine, Lens, or "
                "visual validation; otherwise it is kept as a suggestion for review. Changes that only convert "
                "traditional to simplified Chinese are always ignored."
            )
        )
        gform.addRow(self._gem_all)
        gem_row = QHBoxLayout()
        self._gem_test = QPushButton(tr("Test key"))
        self._gem_test.clicked.connect(self._test_gemini)
        self._gem_lbl = QLabel("")
        self._gem_lbl.setWordWrap(True)
        gem_row.addWidget(self._gem_test)
        gem_row.addWidget(self._gem_lbl, 1)
        gform.addRow(gem_row)
        self._gem_on.toggled.connect(self._toggle_gemini)
        lay.addWidget(g_gem)

        test_row = QHBoxLayout()
        self._test_btn = QPushButton(tr("Test connection"))
        self._test_btn.clicked.connect(self._test_lens)
        self._test_lbl = QLabel("")
        self._test_lbl.setWordWrap(True)
        test_row.addWidget(self._test_btn)
        test_row.addWidget(self._test_lbl, 1)
        lay.addLayout(test_row)
        lay.addStretch()
        return page

    # ── Tab: visual validation ───────────────────────────────────────────────
    def _tab_validation(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        intro = QLabel(
            tr(
                "QiroJudge Vision (ONNX) compares each reading with the video to detect errors "
                "and false positives."
            )
        )
        intro.setObjectName("Hint")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        g_val = QGroupBox(tr("Visual validation"))
        form = QFormLayout(g_val)
        self._val_form = form
        self._val_on = QCheckBox(tr("Use visual validation"))
        self._val_on.toggled.connect(self._toggle_validation)
        form.addRow(self._val_on)

        self._val_quant = QComboBox()
        self._val_quant.addItem(
            tr("QiroJudge Vision (recommended: local ONNX, ultralight and ~100× faster)"),
            "qirojudge",
        )
        self._val_quant.addItem(tr("OneJev-0.8B (optional: local GGUF server)"), "0.8b:Q8_0")
        self._val_quant.addItem(tr("OneJev-0.8B Q4 (optional: laptops and integrated graphics)"), "0.8b:Q4_K_M")
        self._val_quant.addItem(tr("OneJev-4B Q8_0 (optional, slower)"), "4b:Q8_0")
        self._val_quant.addItem(tr("OneJev-4B Q6_K (optional, less memory than Q8_0)"), "4b:Q6_K")
        self._val_quant.addItem(
            tr("Gemini Decision 1 (Google API, no GPU; the subtitle crops are sent to Google)"),
            "gemini",
        )
        self._val_quant.setItemData(
            self._val_quant.count() - 1,
            tr(
                "Uses your Gemini key (Settings → Gemini). Free tier: 50,000 input tokens per minute "
                "(~38 queries/min); same accuracy in tests, but slower in fast mode."
            ),
            Qt.ItemDataRole.ToolTipRole,
        )
        self._val_quant.addItem(tr("Custom model (GGUF or server)…"), "custom")
        self._val_quant.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._val_quant.setMinimumContentsLength(32)
        self._val_quant.setToolTip(
            tr(
                "QiroJudge Vision (ONNX, ~4 MB) validates locally without an external server. "
                "OneJev and Gemini are optional alternatives."
            )
        )
        self._val_quant.currentIndexChanged.connect(self._sync_custom)
        form.addRow(tr("Visual validator:"), self._val_quant)

        # Custom vision GGUF started by the app, or a server URL at /v1/systemone.
        self._custom_box = QGroupBox(tr("Custom model"))
        cform = QFormLayout(self._custom_box)
        mode_row = QHBoxLayout()
        self._custom_gguf_mode = QRadioButton(tr(".gguf file (local)"))
        self._custom_url_mode = QRadioButton(tr("Server (URL)"))
        self._custom_gguf_mode.setChecked(True)
        self._custom_gguf_mode.toggled.connect(self._sync_custom)
        mode_row.addWidget(self._custom_gguf_mode)
        mode_row.addWidget(self._custom_url_mode)
        mode_row.addStretch(1)
        cform.addRow(mode_row)
        self._custom_gguf = QLineEdit()
        self._custom_gguf.setPlaceholderText(tr("C:\\models\\my-model\\model-Q8_0.gguf"))
        gguf_btn = QPushButton("…")
        gguf_btn.clicked.connect(lambda: self._pick_file(self._custom_gguf, tr("GGUF model (*.gguf)")))
        self._custom_gguf_row = self._with_button(self._custom_gguf, gguf_btn)
        cform.addRow(tr("Model:"), self._custom_gguf_row)
        self._custom_mmproj = QLineEdit()
        self._custom_mmproj.setPlaceholderText(tr("Empty = use the *mmproj*.gguf file in the same folder"))
        proj_btn = QPushButton("…")
        proj_btn.clicked.connect(lambda: self._pick_file(self._custom_mmproj, tr("Vision projector (*.gguf)")))
        self._custom_mmproj_row = self._with_button(self._custom_mmproj, proj_btn)
        cform.addRow(tr("Vision (mmproj):"), self._custom_mmproj_row)
        self._custom_url = QLineEdit()
        self._custom_url.setPlaceholderText(tr("https://server/  (must accept POST /v1/systemone with an image)"))
        cform.addRow(tr("URL:"), self._custom_url)
        self._custom_key = QLineEdit()
        self._custom_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._custom_key.setPlaceholderText(tr("Optional"))
        cform.addRow(tr("API key:"), self._custom_key)
        self._custom_name = QLineEdit()
        self._custom_name.setPlaceholderText(tr("Optional: model name on the server"))
        cform.addRow(tr("Name:"), self._custom_name)
        cnote = QLabel(
            tr(
                "Requirements: view images (mmproj), respond to /v1/systemone with probabilities and "
                "correctly identify 5 of 6 sample crops. A “tokenizer” folder (OneJev style) is "
                "required next to the .gguf. With a remote server, subtitle crops are sent to that server."
            )
        )
        cnote.setObjectName("Hint")
        cnote.setWordWrap(True)
        cform.addRow(cnote)
        form.addRow(self._custom_box)
        self._custom_checked = None   # Custom model settings that passed "Check requirements".

        self._val_url = QLineEdit()
        self._val_url.setPlaceholderText("http://127.0.0.1:8000")
        self._val_url.setToolTip(
            tr("Base URL of the external server (OneJev or custom). The test calls /v1/models.")
        )
        form.addRow(tr("Server URL:"), self._val_url)

        self._val_autostart = QCheckBox(tr("Start the server when extraction begins"))
        form.addRow(self._val_autostart)

        self._val_language_check = QCheckBox(tr("Check the visible language"))
        form.addRow(self._val_language_check)
        self._val_languages = QComboBox()
        self._val_languages.addItem(tr("Chinese or English (automatic)"), "zh_en")
        self._val_languages.addItem(tr("Chinese"), "ch")
        self._val_languages.addItem(tr("Spanish"), "es")
        self._val_languages.addItem(tr("Spanish or English"), "es_en")
        self._val_languages.addItem(tr("English"), "en")
        self._val_languages.setToolTip(
            tr(
                "Classifies the image and checks the script recognized by OCR. Mismatches are flagged "
                "for review; language alone does not cause deletion."
            )
        )
        form.addRow(tr("Expected language:"), self._val_languages)
        self._val_simple2 = QCheckBox(tr("Review only the start and end of simple phrases"))
        self._val_simple2.setToolTip(
            tr("Lines with no alternative readings or changes: compares the start and end instead of 3 frames.")
        )
        form.addRow(self._val_simple2)
        self._val_skip_conf = QCheckBox(tr("Skip reviewing high-confidence results"))
        self._val_skip_conf.setToolTip(
            tr(
                "These lines are considered confirmed without running visual validation. This saves a lot "
                "of time but skips the second opinion."
            )
        )
        form.addRow(self._val_skip_conf)
        self._val_mode = QComboBox()
        self._val_mode.addItem(tr("Full (checks all lines)"), "full")
        self._val_mode.addItem(tr("Selective (flashes and uncertain cases only)"), "flash")
        self._val_mode.setToolTip(
            tr(
                "Selective mode checks only very short events, low-confidence events, and those that "
                "differ from their neighbors. In tests it produced the same .ass as full mode in less time."
            )
        )
        form.addRow(tr("Review mode:"), self._val_mode)
        self._val_quarantine = QCheckBox(tr("Set aside isolated symbols and letters without visual evidence"))
        self._val_quarantine.setToolTip(
            tr("Only brief events with three frames of negative evidence. They remain available in Deleted → Restore.")
        )
        form.addRow(self._val_quarantine)

        self._val_timeout = QSpinBox()
        self._val_timeout.setRange(5, 600)
        self._val_timeout.setSuffix(" s")
        form.addRow(tr("Timeout:"), self._val_timeout)

        self._val_correct = QCheckBox(tr("Auto-correct using visual validation"))
        form.addRow(self._val_correct)

        self._val_failure = QComboBox()
        self._val_failure.addItem(tr("Pause extraction"), "pause")
        self._val_failure.addItem(tr("Continue without validation"), "continue")
        self._val_failure.setToolTip(tr("What to do if the visual validator fails or does not respond."))
        form.addRow(tr("On failure:"), self._val_failure)
        lay.addWidget(g_val)

        test_row = QHBoxLayout()
        self._onejev_btn = QPushButton(tr("Test QiroJudge"))
        self._onejev_btn.setToolTip(tr("Checks the local QiroJudge Vision ONNX model (~4 MB)."))
        self._onejev_btn.clicked.connect(self._test_onejev)
        self._onejev_lbl = QLabel("")
        self._onejev_lbl.setWordWrap(True)
        self._req_btn = QPushButton(tr("Check requirements"))
        self._req_btn.setToolTip(
            tr("Starts the selected model and tests it on 6 sample crops: format, vision, and accuracy.")
        )
        self._req_btn.clicked.connect(self._check_requirements)
        test_row.addWidget(self._onejev_btn)
        test_row.addWidget(self._req_btn)
        test_row.addWidget(self._onejev_lbl, 1)
        lay.addLayout(test_row)

        lay.addStretch()
        return page

    # ── Tab: extra ───────────────────────────────────────────────────────────
    def _tab_extra(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)

        # ── Language cleanup ─────────────────────────────────────────────────
        g_clean = QGroupBox(tr("Language cleanup"))
        form = QFormLayout(g_clean)

        intro = QLabel(tr("Reviews results in another language; lines set aside can be restored."))
        intro.setObjectName("Hint")
        intro.setWordWrap(True)
        form.addRow(intro)

        self._clean_on = QCheckBox(tr("Clean up after extraction"))
        self._clean_on.toggled.connect(self._toggle_clean)
        form.addRow(self._clean_on)

        self._clean_lang = QComboBox()
        self._clean_lang.addItem(tr("Same as OCR"), "auto")
        for code, label in _LANGS:
            self._clean_lang.addItem(f"{tr(label)}  ({code})", code)
        self._clean_lang.setToolTip(tr("The language against which results are compared."))
        form.addRow(tr("Expected language:"), self._clean_lang)

        self._clean_ratio = QSpinBox()
        self._clean_ratio.setRange(1, 100)
        self._clean_ratio.setSuffix(" %")
        self._clean_ratio.setToolTip(
            tr(
                'Percentage of letters from another script above which a line is suspicious. At 34%, '
                '"V" and "abc" are flagged; a single letter among six Chinese characters is not.'
            )
        )
        form.addRow(tr("Other-script threshold:"), self._clean_ratio)

        self._clean_verify = QCheckBox(tr("Verify with Google Lens before deleting"))
        self._clean_verify.setToolTip(
            tr("Without this, lines are only flagged for review: nothing is ever deleted without a second opinion.")
        )
        form.addRow(self._clean_verify)

        self._clean_max = QSpinBox()
        self._clean_max.setRange(1, 100000)
        form.addRow(tr("Maximum calls:"), self._clean_max)
        lay.addWidget(g_clean)

        # ── Grouping ─────────────────────────────────────────────────────────
        g_group = QGroupBox(tr("Split line grouping"))
        gform = QFormLayout(g_group)

        gintro = QLabel(tr("Merges fragments of the same phrase and suggests uncertain matches for review."))
        gintro.setObjectName("Hint")
        gintro.setWordWrap(True)
        gform.addRow(gintro)

        self._group_on = QCheckBox(tr("Find split phrases"))
        self._group_on.toggled.connect(self._toggle_group)
        gform.addRow(self._group_on)

        self._group_auto = QCheckBox(tr("Automatically merge obvious matches"))
        gform.addRow(self._group_auto)
        self._group_stable = QCheckBox(tr("Merge split dialogue using the video"))
        self._group_stable.setToolTip(
            tr(
                "During timing review with Complete engine: identical text and gaps of up to 0.5 s, "
                "checked frame by frame. Does not merge a phrase that has disappeared."
            )
        )
        gform.addRow(self._group_stable)

        self._group_suggest = QCheckBox(tr("Show merge suggestions"))
        gform.addRow(self._group_suggest)

        self._group_gap = QDoubleSpinBox()
        self._group_gap.setRange(0.0, 5.0)
        self._group_gap.setSingleStep(0.05)
        self._group_gap.setDecimals(2)
        self._group_gap.setSuffix(" s")
        self._group_gap.setToolTip(tr("Maximum gap between two fragments in the same burst."))
        gform.addRow(tr("Maximum gap:"), self._group_gap)

        self._group_span = QDoubleSpinBox()
        self._group_span.setRange(0.1, 20.0)
        self._group_span.setSingleStep(0.25)
        self._group_span.setDecimals(2)
        self._group_span.setSuffix(" s")
        self._group_span.setToolTip(tr("A burst longer than this is no longer considered a single line."))
        gform.addRow(tr("Maximum duration:"), self._group_span)

        self._group_short = QSpinBox()
        self._group_short.setRange(1, 40)
        self._group_short.setSuffix(tr(" characters"))
        self._group_short.setToolTip(
            tr("Text up to this length is considered an isolated fragment rather than a complete phrase.")
        )
        gform.addRow(tr("Short fragment up to:"), self._group_short)
        lay.addWidget(g_group)
        lay.addStretch()
        return page

    def _toggle_clean(self, on: bool) -> None:
        for w in (self._clean_lang, self._clean_ratio, self._clean_verify, self._clean_max):
            w.setEnabled(on)

    def _toggle_group(self, on: bool) -> None:
        for w in (self._group_auto, self._group_stable, self._group_suggest, self._group_gap,
                  self._group_span, self._group_short):
            w.setEnabled(on)

    # ── Loading and saving ───────────────────────────────────────────────────
    def _load(self) -> None:
        for idx in sorted(self._built_tabs):
            self._load_tab(idx)

    def _load_tab(self, tab_idx: int) -> None:
        g = self.cfg.globals
        if tab_idx == 0:
            ui_lang = str((self.cfg.data.get("ui") or {}).get("language", "en") or "en").strip().lower()
            self._ui_lang.setCurrentIndex(max(0, self._ui_lang.findData(ui_lang)))
            idx = self._lang.findData(g.get("lang", "ch"))
            if idx < 0:
                self._lang.addItem(g.get("lang", "ch"), g.get("lang", "ch"))
                idx = self._lang.count() - 1
            self._lang.setCurrentIndex(idx)
            self._engine.setCurrentIndex(max(0, self._engine.findData(g.get("engine", "paddle"))))
            device = str(g.get("device") or "").strip().lower()
            if device not in ("auto", "gpu", "cpu"):
                device = "gpu" if g.get("use_gpu") else "auto"
            idx = self._device.findData(device)
            self._device.setCurrentIndex(max(0, idx))
            self._perf_profile.setCurrentIndex(max(0, self._perf_profile.findData(str(g.get("perf_profile") or "auto"))))
            self._gpu.setChecked(device == "gpu")
            return

        if tab_idx == 1:
            self._fast_split.setChecked(bool(g.get("fast_split_changes", True)))
            self._conf.setValue(int(g.get("conf_threshold", 75)))
            self._sim.setValue(int(g.get("sim_threshold", 65)))
            self._merge.setValue(float(g.get("merge_similarity", 0.80)))
            self._ocr_models.setCurrentIndex(max(0, self._ocr_models.findData(str(g.get("ocr_models") or "auto"))))
            accel = "paddle" if str(g.get("ocr_backend") or "auto") == "paddle" else str(g.get("ocr_onnx_device") or "auto")
            self._ocr_accel.setCurrentIndex(max(0, self._ocr_accel.findData(accel)))
            self._skip.setValue(int(g.get("frames_to_skip", 0)))
            self._sim_img.setValue(int(g.get("similar_image_threshold", 100)))
            self._sim_px.setValue(int(g.get("similar_pixel_threshold", 25)))
            bright = g.get("brightness_threshold")
            self._bright_on.setChecked(bright is not None)
            self._bright.setValue(int(bright) if bright is not None else 128)
            self._bright.setEnabled(bright is not None)
            return

        if tab_idx == 4:
            o = self.cfg.output
            self._write_ass.setChecked(bool(o.get("write_ass", True)))
            self._write_srt.setChecked(bool(o.get("write_srt", True)))
            self._sign_format.setCurrentIndex(max(0, self._sign_format.findData(o.get("sign_format", "simple"))))
            self._sign_desc_fs.setValue(int(o.get("sign_desc_fs", 40) or 40))
            self._same_dir.setChecked(bool(o.get("save_in_video_dir", True)))
            self._out_dir.setText(o.get("output_dir", ""))
            self._toggle_dir(self._same_dir.isChecked())
            self._autosave.setChecked(bool(o.get("autosave_session", True)))
            self._autosave_every.setValue(int(o.get("autosave_interval_s", 20)))
            self._keep_sessions.setValue(int(o.get("keep_sessions", 10)))
            self._autosave_files.setChecked(bool(o.get("autosave_files", False)))
            self._toggle_autosave(self._autosave.isChecked())
            return

        if tab_idx == 3:
            l = self.cfg.lens
            self._lens_on.setChecked(bool(l.get("enabled", False)))
            self._lens_conf.setValue(int(l.get("trigger_below_conf", 85)))
            self._lens_max.setValue(int(l.get("max_calls", 200)))
            self._lens_delay.setValue(int(l.get("delay_ms", 300)))
            self._lens_lang.setText(l.get("ocr_language", "zh"))
            self._lens_tight.setChecked(bool(l.get("tight_crop", True)))
            self._lens_pad.setValue(int(l.get("crop_padding", 12)))
            self._lens_minh.setValue(int(l.get("min_height", 64)))
            self._lens_retries.setValue(int(l.get("retries", 2)))
            self._lens_retry_delay.setValue(int(l.get("retry_delay_ms", 1500)))
            self._lens_abort.setValue(int(l.get("abort_after_failures", 3)))
            self._lens_timeout.setValue(int(l.get("timeout_s", 60)))
            self._toggle_lens(self._lens_on.isChecked())

            gm = self.cfg.data.get("gemini", {})
            self._gem_on.setChecked(bool(gm.get("enabled", False)))
            from qiroocr.secret_store import has_secret
            self._gem_key.setText(str(gm.get("api_key", "")))
            self._gem_saved = has_secret("gemini")
            if self._gem_saved and not self._gem_key.text():
                self._gem_key.setPlaceholderText(tr("Key saved (encrypted) · enter another to replace it"))
            self._gem_key_lbl.setText(tr("Saved encrypted under your Windows user account.") if self._gem_saved else "")
            idx = self._gem_source.findData(gm.get("source", "video"))
            self._gem_source.setCurrentIndex(max(0, idx))
            self._gem_fps.setValue(float(gm.get("video_fps", 3.0)))
            self._gem_ass.setChecked(bool(gm.get("video_save_ass", False)))
            self._gem_range.setCurrentIndex(max(0, self._gem_range.findData(gm.get("sign_range", "extraction"))))
            self._gem_ranges.setText(str(gm.get("sign_ranges", "")))
            self._gem_model.setCurrentText(str(gm.get("model") or "gemini-3.8-flash"))
            self._gem_text.setChecked(bool(gm.get("fix_text", True)))
            self._gem_signs.setChecked(bool(gm.get("add_signs", True)))
            self._gem_all.setChecked(gm.get("mode", "safe") == "apply_all")
            self._toggle_gemini(self._gem_on.isChecked())
            return

        if tab_idx == 5:
            c = self.cfg.cleanup
            self._clean_on.setChecked(bool(c.get("enabled", False)))
            idx = self._clean_lang.findData(c.get("expected_language", "auto"))
            self._clean_lang.setCurrentIndex(max(0, idx))
            self._clean_ratio.setValue(int(round(float(c.get("foreign_ratio", 0.34)) * 100)))
            self._clean_verify.setChecked(bool(c.get("verify_with_lens", True)))
            self._clean_max.setValue(int(c.get("max_calls", 200)))
            self._toggle_clean(self._clean_on.isChecked())

            gr = self.cfg.grouping
            self._group_on.setChecked(bool(gr.get("enabled", True)))
            self._group_auto.setChecked(bool(gr.get("auto_apply", True)))
            self._group_suggest.setChecked(bool(gr.get("suggest", True)))
            self._group_gap.setValue(float(gr.get("max_gap_s", 0.30)))
            self._group_span.setValue(float(gr.get("max_burst_s", 1.50)))
            self._group_stable.setChecked(bool(gr.get("stable_dialogues", True)))
            self._group_short.setValue(int(gr.get("short_len", 4)))
            self._toggle_group(self._group_on.isChecked())
            return

        if tab_idx == 2:
            v = _cfg_block(self.cfg, "validation")
            self._val_on.setChecked(bool(v.get("enabled", _VALIDATION_DEFAULTS["enabled"])))
            self._val_url.setText(str(v.get("url") or _VALIDATION_DEFAULTS["url"]))
            size = str(v.get("model") or "0.8b").lower()
            backend = str(v.get("backend") or "qirojudge").lower()
            if backend == "qirojudge":
                qkey = "qirojudge"
            elif backend == "custom":
                qkey = "custom"
            elif backend == "gemini":
                qkey = "gemini"
            elif backend == "onejev":
                qkey = (f"0.8b:{v.get('quantization') if v.get('quantization') == 'Q4_K_M' else 'Q8_0'}"
                        if size != "4b" else f"4b:{v.get('quantization') or 'Q8_0'}")
            else:
                qkey = "qirojudge"
            qidx = self._val_quant.findData(qkey)
            self._val_quant.setCurrentIndex(max(0, qidx))
            custom = v.get("custom") if isinstance(v.get("custom"), dict) else {}
            (self._custom_url_mode if custom.get("mode") == "url" else self._custom_gguf_mode).setChecked(True)
            self._custom_gguf.setText(str(custom.get("gguf") or ""))
            self._custom_mmproj.setText(str(custom.get("mmproj") or ""))
            self._custom_url.setText(str(custom.get("url") or ""))
            self._custom_key.setText(str(custom.get("api_key") or ""))
            self._custom_name.setText(str(custom.get("name") or ""))
            self._custom_checked = self._custom_settings() if custom.get("checked") else None
            self._sync_custom()
            self._val_language_check.setChecked(bool(v.get("language_check", True)))
            self._val_languages.setCurrentIndex(max(0, self._val_languages.findData(v.get("expected_languages", "zh_en"))))
            self._val_quarantine.setChecked(bool(v.get("quarantine_noise", True)))
            self._val_simple2.setChecked(int(v.get("simple_samples", 2)) == 2)
            self._val_skip_conf.setChecked(bool(v.get("skip_confident", True)))
            flash = bool(v.get("selective", False)) and str(v.get("selective_mode") or "balanced") == "flash"
            self._val_mode.setCurrentIndex(max(0, self._val_mode.findData("flash" if flash else "full")))
            self._val_timeout.setValue(int(v.get("timeout_s", _VALIDATION_DEFAULTS["timeout_s"])))
            self._val_correct.setChecked(bool(v.get("auto_correct", True)))
            fidx = self._val_failure.findData(str(v.get("on_failure") or "pause"))
            self._val_failure.setCurrentIndex(max(0, fidx))
            self._val_autostart.setChecked(bool(v.get("auto_start", True)))
            self._toggle_validation(self._val_on.isChecked())

    def _save(self) -> None:
        if self._defer_close("save"):
            return
        if 2 in self._built_tabs and not self._custom_ready():
            return
        g = self.cfg.globals
        ui = _cfg_block_write(self.cfg, "ui")
        valid_langs = {code for code, _ in available_languages()}
        new_lang = self._ui_lang.currentData() or "en"
        if new_lang not in valid_langs:
            new_lang = "en"
        lang_changed = ui.get("language", "en") != new_lang
        if lang_changed:
            ui["language"] = new_lang
        g["lang"] = self._lang.currentData()
        g["engine"] = self._engine.currentData() or "paddle"
        device = self._device.currentData() or "auto"
        g["device"] = device
        g["use_gpu"] = device == "gpu"
        g["perf_profile"] = self._perf_profile.currentData() or "auto"
        from qiroocr.extraction.hardware import resolve_perf_profile
        rec = resolve_perf_profile(g)
        if g["perf_profile"] != "auto":
            g["batch_size"] = rec["batch_size"]
            g["ocr_chunks"] = rec["ocr_chunks"]
        self._gpu.setChecked(device == "gpu")

        if 1 in self._built_tabs:
            g["fast_split_changes"] = self._fast_split.isChecked()
            g["conf_threshold"] = self._conf.value()
            g["sim_threshold"] = self._sim.value()
            g["merge_similarity"] = round(self._merge.value(), 2)
            g["ocr_models"] = self._ocr_models.currentData() or "auto"
            accel = self._ocr_accel.currentData() or "auto"
            g["ocr_backend"] = "paddle" if accel == "paddle" else "auto"
            g["ocr_onnx_device"] = "auto" if accel == "paddle" else accel
            g["frames_to_skip"] = self._skip.value()
            g["similar_image_threshold"] = self._sim_img.value()
            g["similar_pixel_threshold"] = self._sim_px.value()
            g["brightness_threshold"] = self._bright.value() if self._bright_on.isChecked() else None

        if 4 in self._built_tabs:
            o = self.cfg.output
            o["write_ass"] = self._write_ass.isChecked()
            o["write_srt"] = self._write_srt.isChecked()
            o["sign_format"] = self._sign_format.currentData() or "simple"
            o["sign_desc_fs"] = self._sign_desc_fs.value()
            o["save_in_video_dir"] = self._same_dir.isChecked()
            o["output_dir"] = self._out_dir.text().strip()
            o["autosave_session"] = self._autosave.isChecked()
            o["autosave_interval_s"] = self._autosave_every.value()
            o["keep_sessions"] = self._keep_sessions.value()
            o["autosave_files"] = self._autosave_files.isChecked()

        if 3 in self._built_tabs:
            l = self.cfg.lens
            l["enabled"] = self._lens_on.isChecked()
            l["trigger_below_conf"] = self._lens_conf.value()
            l["max_calls"] = self._lens_max.value()
            l["delay_ms"] = self._lens_delay.value()
            l["ocr_language"] = self._lens_lang.text().strip() or "zh"
            l["tight_crop"] = self._lens_tight.isChecked()
            l["crop_padding"] = self._lens_pad.value()
            l["min_height"] = self._lens_minh.value()
            l["retries"] = self._lens_retries.value()
            l["retry_delay_ms"] = self._lens_retry_delay.value()
            l["abort_after_failures"] = self._lens_abort.value()
            l["timeout_s"] = self._lens_timeout.value()

            gm = self.cfg.data.setdefault("gemini", {})
            gm["enabled"] = self._gem_on.isChecked()
            key = self._gem_key.text().strip()
            if key:                                  # The key is never saved in config.json.
                from qiroocr.secret_store import save_secret
                save_secret("gemini", key)
            gm["api_key"] = ""
            gm["source"] = self._gem_source.currentData() or "video"
            gm["video_fps"] = self._gem_fps.value()
            gm["video_save_ass"] = self._gem_ass.isChecked()
            gm["sign_range"] = self._gem_range.currentData() or "extraction"
            gm["sign_ranges"] = self._gem_ranges.text().strip()
            gm["model"] = self._gem_model.currentText().strip() or "gemini-3.8-flash"
            gm["fix_text"] = self._gem_text.isChecked()
            gm["add_signs"] = self._gem_signs.isChecked()
            gm["mode"] = "apply_all" if self._gem_all.isChecked() else "safe"

        if 5 in self._built_tabs:
            c = self.cfg.cleanup
            c["enabled"] = self._clean_on.isChecked()
            c["expected_language"] = self._clean_lang.currentData()
            c["foreign_ratio"] = round(self._clean_ratio.value() / 100, 2)
            c["verify_with_lens"] = self._clean_verify.isChecked()
            c["max_calls"] = self._clean_max.value()

            gr = self.cfg.grouping
            gr["enabled"] = self._group_on.isChecked()
            gr["auto_apply"] = self._group_auto.isChecked()
            gr["suggest"] = self._group_suggest.isChecked()
            gr["max_gap_s"] = round(self._group_gap.value(), 2)
            gr["max_burst_s"] = round(self._group_span.value(), 2)
            gr["stable_dialogues"] = self._group_stable.isChecked()
            gr["short_len"] = self._group_short.value()

        if 2 in self._built_tabs:
            v = _cfg_block_write(self.cfg, "validation")
            v["enabled"] = self._val_on.isChecked()
            v["url"] = self._val_url.text().strip() or _VALIDATION_DEFAULTS["url"]
            choice = self._choice()
            v["backend"] = choice["backend"]
            if choice["backend"] not in ("custom", "gemini", "qirojudge"):
                v["model"], v["quantization"] = choice["model"], choice["quantization"]
            v["custom"] = dict(self._custom_settings(), checked=self._custom_checked == self._custom_settings())
            v["language_check"] = self._val_language_check.isChecked()
            v["expected_languages"] = self._val_languages.currentData() or "zh_en"
            v["quarantine_noise"] = self._val_quarantine.isChecked()
            v["simple_samples"] = 2 if self._val_simple2.isChecked() else 3
            v["skip_confident"] = self._val_skip_conf.isChecked()
            if self._val_mode.currentData() == "flash":
                v["selective"], v["selective_mode"] = True, "flash"
            else:
                v["selective"] = False
            v["timeout_s"] = self._val_timeout.value()
            v["auto_correct"] = self._val_correct.isChecked()
            v["on_failure"] = self._val_failure.currentData() or "pause"
            v["auto_start"] = self._val_autostart.isChecked()

        self.cfg.save()
        self.saved.emit()
        if lang_changed:
            self._apply_interface_language()

    def _host_busy(self) -> bool:
        widget = self.parent()
        while widget is not None:
            busy = getattr(widget, "_busy", None)
            if callable(busy):
                try:
                    return bool(busy())
                except Exception:
                    return False
            widget = widget.parent()
        return False

    def _apply_interface_language(self) -> None:
        """Read the language on startup; reopen the app if no extraction is running."""
        if self._host_busy():
            QMessageBox.information(
                self,
                tr("Interface language"),
                tr(
                    "The language was saved. It will be applied the next time you open the app, after "
                    "the current extraction finishes."
                ),
            )
            return
        QMessageBox.information(
            self,
            tr("Interface language"),
            tr("The language was saved. The app will reopen in the selected language."),
        )
        relaunch()

    # ── Interaction ──────────────────────────────────────────────────────────
    def _toggle_dir(self, same: bool) -> None:
        self._out_dir.setEnabled(not same)
        self._browse.setEnabled(not same)

    def _toggle_autosave(self, on: bool) -> None:
        for w in (self._autosave_every, self._keep_sessions, self._autosave_files):
            w.setEnabled(on)

    def _toggle_lens(self, on: bool) -> None:
        for w in (self._lens_conf, self._lens_max, self._lens_delay, self._lens_lang,
                  self._lens_tight, self._lens_pad, self._lens_minh,
                  self._lens_retries, self._lens_retry_delay, self._lens_abort,
                  self._lens_timeout):
            w.setEnabled(on)

    def _toggle_gemini(self, on: bool) -> None:
        for w in (self._gem_key, self._gem_model, self._gem_text, self._gem_signs, self._gem_all, self._gem_test,
                  self._gem_source, self._gem_ass, self._gem_range):
            w.setEnabled(on)
        self._gem_fps.setEnabled(on and self._gem_source.currentData() == "video")
        self._gem_ranges.setEnabled(on and self._gem_range.currentData() == "custom")

    def _test_gemini(self) -> None:
        """Check the key and confirm the selected model is available to the account."""
        self._gem_test.setEnabled(False)
        self._gem_lbl.setText(tr("Testing…"))
        self._gem_worker = GeminiTestWorker(self._gem_key.text().strip(), self._gem_model.currentText().strip())
        self._gem_worker.done.connect(self._on_gemini_test)
        self._gem_worker.start()

    def _on_gemini_test(self, ok: bool, message: str) -> None:
        self._gem_test.setEnabled(True)
        self._gem_lbl.setText(message)
        self._gem_lbl.setObjectName("StatusOk" if ok else "StatusError")
        self._gem_lbl.style().unpolish(self._gem_lbl)
        self._gem_lbl.style().polish(self._gem_lbl)

    def _toggle_validation(self, on: bool) -> None:
        for w in (self._val_url, self._val_quant, self._val_timeout, self._val_correct,
                  self._val_failure, self._val_autostart, self._val_language_check, self._val_languages,
                  self._val_quarantine, self._val_simple2, self._val_skip_conf, self._val_mode,
                  self._onejev_btn, self._req_btn):
            w.setEnabled(on)
        if hasattr(self, "_custom_box"):
            self._sync_custom()

    def _sync_gpu_checkbox(self, _index: int = 0) -> None:
        self._gpu.setChecked(self._device.currentData() == "gpu")

    # ── Decision model ───────────────────────────────────────────────────────
    def _choice(self) -> dict:
        data = str(self._val_quant.currentData() or "qirojudge")
        if data == "qirojudge":
            return {"backend": "qirojudge"}
        if data == "custom":
            return {"backend": "custom"}
        if data == "gemini":
            return {"backend": "gemini"}
        size, _, quant = data.partition(":")
        return {"backend": "onejev", "model": size, "quantization": quant or "Q8_0"}

    def _custom_settings(self) -> dict:
        return {
            "mode": "url" if self._custom_url_mode.isChecked() else "gguf",
            "gguf": self._custom_gguf.text().strip(),
            "mmproj": self._custom_mmproj.text().strip(),
            "url": self._custom_url.text().strip(),
            "api_key": self._custom_key.text().strip(),
            "name": self._custom_name.text().strip(),
        }

    def _set_form_row_visible(self, widget: QWidget, visible: bool) -> None:
        """Hide or show a complete QFormLayout row together with its help label."""
        form = getattr(self, "_val_form", None)
        if form is not None:
            form.setRowVisible(widget, visible)
        entry = self._field_hints.get(id(widget))
        if entry is not None:
            hint_form, hint = entry
            hint_form.setRowVisible(hint, visible)

    def _sync_custom(self, *_args) -> None:
        backend = self._choice()["backend"]
        custom = backend == "custom"
        self._custom_box.setVisible(custom)
        url = self._custom_url_mode.isChecked()
        for w in (self._custom_gguf_row, self._custom_mmproj_row):
            w.setEnabled(not url)
        for w in (self._custom_url, self._custom_key, self._custom_name):
            w.setEnabled(url)
        # Server controls (URL and auto-start) only apply to OneJev or a custom server.
        show_server = backend not in ("qirojudge", "gemini")
        self._set_form_row_visible(self._val_url, show_server)
        self._set_form_row_visible(self._val_autostart, show_server)
        self._val_url.setEnabled(self._val_on.isChecked() and show_server)
        self._val_autostart.setEnabled(self._val_on.isChecked() and show_server)
        if backend == "qirojudge":
            self._onejev_btn.setText(tr("Test QiroJudge"))
            self._onejev_btn.setToolTip(tr("Checks the local QiroJudge Vision ONNX model (~4 MB)."))
        else:
            self._onejev_btn.setText(tr("Test server"))
            self._onejev_btn.setToolTip(tr("GET /v1/models in a thread without blocking the UI."))

    def _custom_ready(self) -> bool:
        """Save the custom model only if these settings passed "Check requirements"."""
        if not self._val_on.isChecked() or self._choice()["backend"] != "custom":
            return True
        if self._custom_checked == self._custom_settings():
            return True
        QMessageBox.warning(
            self,
            tr("Custom model"),
            tr(
                "Before saving, click “Check requirements” and wait for the model to pass all tests "
                "(or choose another decision model)."
            ),
        )
        return False

    def _validation_settings(self) -> dict:
        v = dict(_cfg_block(self.cfg, "validation"))
        v.update(self._choice())
        v["custom"] = self._custom_settings()
        v["url"] = self._val_url.text().strip() or _VALIDATION_DEFAULTS["url"]
        v["timeout_s"] = max(120, int(self._val_timeout.value()))
        v["cache_dir"] = ".cache/qirojudge"
        return v

    def _check_requirements(self) -> None:
        self._req_btn.setEnabled(False)
        self._onejev_btn.setEnabled(False)
        settings = self._validation_settings()
        self._set_onejev_result(None, tr("Checking requirements…"))
        self._req_worker = RequirementsWorker(settings)
        self._req_worker.progress.connect(lambda text: self._set_onejev_result(None, tr(text)))
        self._req_worker.done.connect(lambda results: self._on_requirements(results, settings))
        self._req_worker.start()

    def _on_requirements(self, results, settings) -> None:
        from qiroocr.validation.requirements import passed
        self._req_btn.setEnabled(True)
        self._onejev_btn.setEnabled(True)
        ok = passed(results)
        if ok and settings.get("backend") == "custom":
            self._custom_checked = settings["custom"]
        lines = [
            ("✓ " if good else "✗ ") + tr(name) + (": " + tr(detail.split("\n")[0]) if detail else "")
            for name, good, detail in results
        ]
        prefix = tr("Meets the requirements.\n") if ok else tr("Does not meet the requirements.\n")
        self._set_onejev_result(ok, prefix + "\n".join(lines))
        self._onejev_lbl.setToolTip("\n\n".join(f"{tr(name)}\n{tr(detail)}" for name, _, detail in results))

    def _pick_file(self, edit: QLineEdit, pattern: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Choose file"), edit.text(), pattern)
        if path:
            edit.setText(path)

    @staticmethod
    def _with_button(edit: QLineEdit, button: QPushButton) -> QWidget:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(edit, 1)
        lay.addWidget(button)
        return row

    def _pick_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Output folder"), self._out_dir.text())
        if folder:
            self._out_dir.setText(folder)

    def _test_lens(self) -> None:
        """Run the Lens test in a thread because environment startup and the call take seconds."""
        from qiroocr.workers import LensTestWorker

        # Test the current on-screen values before saving.
        probe = self.cfg
        probe.lens["ocr_language"] = self._lens_lang.text().strip() or "zh"

        self._test_btn.setEnabled(False)
        self._set_test_result(None, tr("Testing… (the first time takes a few seconds)"))

        self._test_worker = LensTestWorker(probe)
        self._test_worker.done.connect(self._on_test_done)
        self._test_worker.start()

    def _on_test_done(self, ok: bool, message: str) -> None:
        self._test_btn.setEnabled(True)
        self._set_test_result(ok, tr(message))

    def _set_test_result(self, ok: bool | None, message: str) -> None:
        self._test_lbl.setText(message)
        self._test_lbl.setObjectName(
            "Hint" if ok is None else ("StatusOk" if ok else "StatusError")
        )
        self._test_lbl.style().unpolish(self._test_lbl)
        self._test_lbl.style().polish(self._test_lbl)

    def _diagnose_gpu(self) -> None:
        """Run hardware and OCR diagnostics off the UI thread."""
        mode = self._device.currentData() or "auto"
        self._gpu_btn.setEnabled(False)
        self._set_gpu_result(None, trf("Checking hardware and OCR ({})…", mode))
        if 1 in self._built_tabs:
            ocr_models = self._ocr_models.currentData() or "auto"
            accel = self._ocr_accel.currentData() or "auto"
        else:
            g = self.cfg.globals
            ocr_models = str(g.get("ocr_models") or "auto")
            accel = "paddle" if str(g.get("ocr_backend") or "auto") == "paddle" else str(g.get("ocr_onnx_device") or "auto")
        cfg_g = {
            "device": mode,
            "perf_profile": self._perf_profile.currentData() or "auto",
            "ocr_models": ocr_models,
            "ocr_backend": "paddle" if accel == "paddle" else "auto",
            "ocr_onnx_device": "auto" if accel == "paddle" else accel,
        }
        self._gpu_worker = GpuDiagnoseWorker(mode, cfg_g)
        self._gpu_worker.done.connect(self._on_gpu_done)
        self._gpu_worker.start()

    def _on_gpu_done(self, info: object) -> None:
        self._gpu_btn.setEnabled(True)
        data = info if isinstance(info, dict) else {}
        device = str(data.get("device") or "")
        name = str(data.get("name") or "")
        note = str(data.get("note") or "")
        paddle = str(data.get("paddle") or "")
        parts = [p for p in (device, name, trf("Paddle {}", paddle) if paddle else "", tr(note) if note else "") if p]
        message = " · ".join(parts) if parts else tr("No diagnostic response.")
        failed = (not device) or note.lower().startswith(
            ("error", "traceback", "attributeerror", "importerror",
             "modulenotfounderror", "typeerror", "runtimeerror"))
        self._set_gpu_result(not failed, message)

    def _set_gpu_result(self, ok: bool | None, message: str) -> None:
        self._gpu_lbl.setText(message)
        self._gpu_lbl.setObjectName(
            "Hint" if ok is None else ("StatusOk" if ok else "StatusError")
        )
        self._gpu_lbl.style().unpolish(self._gpu_lbl)
        self._gpu_lbl.style().polish(self._gpu_lbl)

    def _test_onejev(self) -> None:
        """Request /v1/models in a thread: the real server responds, or the error is reported."""
        url = self._val_url.text().strip() or _VALIDATION_DEFAULTS["url"]
        timeout_s = int(self._val_timeout.value())
        self._onejev_btn.setEnabled(False)
        self._set_onejev_result(None, tr("Querying /v1/models…"))
        self._onejev_worker = OneJevTestWorker(
            url,
            timeout_s,
            self._val_quant.currentData(),
            self._val_autostart.isChecked(),
            self._validation_settings(),
        )
        self._onejev_worker.done.connect(self._on_onejev_done)
        self._onejev_worker.start()

    def _on_onejev_done(self, ok: bool, message: str) -> None:
        self._onejev_btn.setEnabled(True)
        self._set_onejev_result(ok, message)

    def _set_onejev_result(self, ok: bool | None, message: str) -> None:
        self._onejev_lbl.setText(message)
        self._onejev_lbl.setObjectName(
            "Hint" if ok is None else ("StatusOk" if ok else "StatusError")
        )
        self._onejev_lbl.style().unpolish(self._onejev_lbl)
        self._onejev_lbl.style().polish(self._onejev_lbl)


class SettingsDialog(QDialog):
    """Thin modal host for the embeddable settings page."""

    def __init__(self, cfg, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle(tr("Settings"))
        ensure_app_stylesheet(self)
        self.resize(640, 700)
        layout = QVBoxLayout(self)
        self.page = SettingsPage(cfg, self)
        layout.addWidget(self.page)
        self.page.saved.connect(self.accept)
        self.page.cancelled.connect(self._finish_reject)

    def __getattr__(self, name):
        page = self.__dict__.get("page")
        if page is not None:
            if not hasattr(page, name) and hasattr(page, "_ensure_all_tabs"):
                page._ensure_all_tabs()
            if hasattr(page, name):
                return getattr(page, name)
        raise AttributeError(name)

    def _finish_reject(self) -> None:
        self.done(QDialog.DialogCode.Rejected)

    def reject(self):
        self.page.reject()

    def closeEvent(self, event):
        if self.page._defer_close("reject"):
            event.ignore()
        else:
            super().closeEvent(event)


class GpuDiagnoseWorker(QThread):
    """Run GPU/CPU diagnostics and hardware summary off the UI thread."""

    done = Signal(object)

    def __init__(self, mode: str, cfg_globals: dict | None = None) -> None:
        super().__init__()
        self._mode = mode or "auto"
        self._cfg_globals = dict(cfg_globals or {})

    def run(self) -> None:
        try:
            from qiroocr.extraction.hardware import hardware_summary
            from qiroocr.extraction.paddle_runner import OcrPool

            pool = OcrPool(self._mode, is_cancelled=self.isInterruptionRequested)
            if self._cfg_globals:
                pool.models = self._cfg_globals.get("ocr_models", "auto")
                pool.backend = self._cfg_globals.get("ocr_backend", "auto")
                pool.onnx_device = self._cfg_globals.get("ocr_onnx_device", "auto")
            try:
                pool.get("ch")
                result = pool.status
            finally:
                pool.close()
            hw = hardware_summary(self._cfg_globals)
            if not isinstance(result, dict):
                result = {"device": "", "name": "", "note": str(result)}
            else:
                result = dict(result)
                result.setdefault("device", "")
                result.setdefault("name", "")
                existing_note = str(result.get("note") or "")
                hw_txt = hw.get("summary_text", "")
                result["note"] = f"{existing_note} · {hw_txt}".strip(" ·")
        except Exception as exc:
            result = {"device": "", "name": "", "note": f"{type(exc).__name__}: {exc}"}
        self.done.emit(result)


class RequirementsWorker(QThread):
    """Check decision model requirements off the UI thread."""

    progress = Signal(str)
    done = Signal(object)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def run(self):
        from qiroocr.validation.requirements import check_model
        try:
            results = check_model(
                self.settings,
                progress=self.progress.emit,
                is_cancelled=self.isInterruptionRequested,
            )
        except Exception as exc:
            results = [(tr("Check"), False, f"{type(exc).__name__}: {exc}")]
        self.done.emit(results)


class GeminiTestWorker(QThread):
    """Test the Gemini key by listing account models and finding the selected one."""

    done = Signal(bool, str)

    def __init__(self, key, model):
        super().__init__()
        self.key, self.model = key, model

    def run(self):
        from qiroocr.gemini.client import GeminiClient, GeminiError
        try:
            models = GeminiClient({"api_key": self.key, "model": self.model, "retries": 1, "timeout_s": 30}).list_models()
        except GeminiError as exc:
            self.done.emit(False, tr(str(exc)))
            return
        model = self.model.removeprefix("models/")
        if model in models:
            self.done.emit(True, trf("Valid key · {} available.", model))
        else:
            flash = [m for m in models if "flash" in m][:4]
            self.done.emit(
                False,
                trf(
                    "Valid key, but “{}” is not in your account. Try: {}",
                    model,
                    ", ".join(flash or models[:4]),
                ),
            )


class OneJevTestWorker(QThread):
    """Verify the announced local model, starting and releasing it if requested."""

    done = Signal(bool, str)

    def __init__(self, url, timeout_s, quant="0.8b:Q8_0", auto_start=True, settings=None):
        size, _, quant = str(quant or "0.8b:Q8_0").partition(":") if ":" in str(quant) else ("4b", "", quant)
        super().__init__()
        self.settings = {
            "url": url,
            "timeout_s": timeout_s,
            "model": size,
            "quantization": quant or "Q8_0",
            "auto_start": auto_start,
        }
        if settings:
            self.settings = dict(settings, url=url, timeout_s=timeout_s, auto_start=auto_start)

    def run(self):
        from qiroocr.validation.client import OneJevClient, ValidationUnavailable, validation_client
        from qiroocr.validation.runtime import LocalRuntime
        if str(self.settings.get("backend") or "").lower() == "qirojudge":
            try:
                client = validation_client(self.settings)
                model = client.ping()
                self.done.emit(True, trf("{} · local ONNX model ready (~4 MB)", model))
            except Exception as exc:
                self.done.emit(False, tr(str(exc)))
            return
        runtime = LocalRuntime(self.settings, self.isInterruptionRequested)
        try:
            client = OneJevClient(self.settings)
            try:
                model = client.ping()
            except ValidationUnavailable as exc:
                if not (exc.unreachable or exc.occupied) or not self.settings["auto_start"]:
                    raise
                runtime.start()
                model = client.ping()
            self.done.emit(
                True,
                model + tr(" · remote server available" if client.remote else " · local server available"),
            )
        except Exception as exc:
            self.done.emit(False, tr(str(exc)))
        finally:
            runtime.close()


def _model_names(data: object) -> list[str]:
    """Extract real IDs from /v1/models; do not invent names."""
    payload = data
    if isinstance(data, dict):
        for key in ("data", "models", "model"):
            if key in data:
                payload = data[key]
                break
    names: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                ident = item.get("id") or item.get("name") or item.get("model")
                if ident:
                    names.append(str(ident))
            elif item:
                names.append(str(item))
    elif isinstance(payload, dict):
        ident = payload.get("id") or payload.get("name")
        if ident:
            names.append(str(ident))
        else:
            names.extend(str(k) for k in payload.keys())
    elif payload:
        names.append(str(payload))
    return names


def _cfg_block(cfg, name: str) -> dict:
    """Read cfg.validation / cfg.signs when AppConfig exposes them; otherwise data[name]."""
    if hasattr(cfg, name):
        try:
            cand = getattr(cfg, name)
        except Exception:
            cand = None
        if isinstance(cand, dict):
            return cand
    data = getattr(cfg, "data", None)
    if isinstance(data, dict) and isinstance(data.get(name), dict):
        return data[name]
    return {}


def _cfg_block_write(cfg, name: str) -> dict:
    """Return the live dict for persisting the block, creating it in data if needed."""
    if hasattr(cfg, name):
        try:
            cand = getattr(cfg, name)
        except Exception:
            cand = None
        if isinstance(cand, dict):
            return cand
    data = getattr(cfg, "data", None)
    if isinstance(data, dict):
        existing = data.get(name)
        if isinstance(existing, dict):
            return existing
        data[name] = {}
        return data[name]
    return {}
