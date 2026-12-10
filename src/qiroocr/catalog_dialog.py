"""Select and preview an Aegisub catalog style for a zone."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qiroocr import ass_styles
from qiroocr.i18n import tr, trf
from qiroocr.models import StyleSpec
from qiroocr.theme import ensure_app_stylesheet


class CatalogDialog(QDialog):
    """Select a catalog style; ``chosen_style()`` returns the selection."""

    def __init__(
        self, parent: QWidget | None = None, current_name: str | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Aegisub styles"))
        ensure_app_stylesheet(self)
        self.setMinimumSize(560, 480)
        self._styles: list[StyleSpec] = []
        self._chosen: StyleSpec | None = None
        self._keep_name = current_name
        self._build()
        self._load_catalogs()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(9)

        folder = ass_styles.catalog_dir()
        head = QLabel(trf("Aegisub catalogs in <code>{}</code>", folder))
        head.setObjectName("Hint")
        head.setWordWrap(True)
        root.addWidget(head)

        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Catalog:")))
        self._catalogs = QComboBox()
        self._catalogs.currentIndexChanged.connect(self._load_styles)
        row.addWidget(self._catalogs, 1)
        self._browse = QPushButton(tr("Open another…"))
        self._browse.setToolTip(tr("Load a .sty or .ass from any folder"))
        self._browse.clicked.connect(self._open_other)
        row.addWidget(self._browse)
        root.addLayout(row)

        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_row)
        self._list.itemDoubleClicked.connect(lambda _i: self._accept_choice())
        root.addWidget(self._list, 1)

        self._detail = QLabel("")
        self._detail.setObjectName("Hint")
        self._detail.setWordWrap(True)
        self._detail.setMinimumHeight(46)
        self._detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        root.addWidget(self._detail)

        self._keep_check = QLabel("")
        self._keep_check.setObjectName("Hint")
        root.addWidget(self._keep_check)

        buttons = QDialogButtonBox()
        self._use = buttons.addButton(
            tr("Use this style"), QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._use.setObjectName("Primary")
        self._use.clicked.connect(self._accept_choice)
        cancel = buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        cancel.clicked.connect(self.reject)
        root.addWidget(buttons)

    # ── Loading ──────────────────────────────────────────────────────────────
    def _load_catalogs(self) -> None:
        self._catalogs.blockSignals(True)
        self._catalogs.clear()
        for path in ass_styles.list_catalogs():
            self._catalogs.addItem(path.stem, str(path))
        self._catalogs.blockSignals(False)

        if self._catalogs.count() == 0:
            self._detail.setText(
                tr('No catalogs found. You can open a .sty or .ass with "Open another…".')
            )
            self._use.setEnabled(False)
            return
        self._catalogs.setCurrentIndex(0)
        self._load_styles(0)

    def _load_styles(self, _index: int) -> None:
        path = self._catalogs.currentData()
        self._styles = ass_styles.read_catalog(Path(path)) if path else []
        self._fill_list()

    def _fill_list(self) -> None:
        self._list.clear()
        for style in self._styles:
            item = QListWidgetItem(f"{style.ass_name()}      {style.summary()}")
            self._list.addItem(item)
        self._use.setEnabled(bool(self._styles))
        if self._styles:
            self._list.setCurrentRow(0)
        else:
            self._detail.setText(tr("This catalog has no readable styles."))

    def _open_other(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Open styles"),
            str(ass_styles.catalog_dir()),
            tr("Aegisub styles (*.sty *.ass);;All (*)"),
        )
        if not path:
            return
        styles = ass_styles.read_catalog(Path(path))
        if not styles:
            QMessageBox.warning(
                self, tr("Styles"), tr('No "Style:" lines found in that file.')
            )
            return
        self._catalogs.blockSignals(True)
        self._catalogs.addItem(Path(path).stem, path)
        self._catalogs.setCurrentIndex(self._catalogs.count() - 1)
        self._catalogs.blockSignals(False)
        self._styles = styles
        self._fill_list()

    # ── Selection ────────────────────────────────────────────────────────────
    def _on_row(self, row: int) -> None:
        if not (0 <= row < len(self._styles)):
            self._detail.setText("")
            return
        s = self._styles[row]
        self._detail.setText(
            trf(
                "<b>{}</b> — {} {}<br>text {} · outline {} ({}) · shadow {} · margins {}/{}/{}",
                s.ass_name(),
                s.font,
                s.size,
                s.primary,
                s.outline_color,
                s.outline,
                s.shadow,
                s.margin_l,
                s.margin_r,
                s.margin_v,
            )
        )
        if self._keep_name and s.ass_name() != self._keep_name:
            self._keep_check.setText(
                trf('The zone style will be renamed "{}".', s.ass_name())
            )
        else:
            self._keep_check.setText("")

    def _accept_choice(self) -> None:
        row = self._list.currentRow()
        if 0 <= row < len(self._styles):
            self._chosen = StyleSpec.from_dict(self._styles[row].to_dict())
            self.accept()

    def chosen_style(self) -> StyleSpec | None:
        return self._chosen
