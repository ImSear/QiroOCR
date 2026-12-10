"""Edit a zone's ASS style with a preview."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFontComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import tr, trf
from qiroocr.models import ALIGNMENTS, StyleSpec
from qiroocr.theme import C, ensure_app_stylesheet


class ColorButton(QPushButton):
    """Display a color and open a picker when clicked."""

    def __init__(self, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self.setFixedSize(QSize(56, 26))
        self.clicked.connect(self._pick)
        self._refresh()

    def color_hex(self) -> str:
        return self._color.name().upper()

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self._refresh()

    def _refresh(self) -> None:
        self.setStyleSheet(
            f"background: {self._color.name()}; border: 1px solid {C['border_hi']};"
            f"border-radius: 4px;"
        )

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(self._color, self, tr("Choose color"))
        if chosen.isValid():
            self._color = chosen
            self._refresh()
            self.clicked.emit()  # The dialog repaints the preview.


class StylePreview(QWidget):
    """Draw sample text with the style's outline and colors."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._style = StyleSpec()
        self._text = tr("示例字幕 · Sample text")
        self.setMinimumHeight(96)

    def set_style(self, style: StyleSpec) -> None:
        self._style = style
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(C["canvas"]))

        s = self._style
        # Use a fixed preview scale; the actual size in video pixels would not fit.
        font = QFont(s.font, 22)
        font.setBold(s.bold)
        font.setItalic(s.italic)
        p.setFont(font)

        metrics = QFontMetrics(font)
        tw = metrics.horizontalAdvance(self._text)
        x = (self.width() - tw) / 2
        y = self.height() / 2 + metrics.ascent() / 2

        path = QPainterPath()
        path.addText(x, y, font, self._text)

        if s.shadow > 0:
            shadow = QPainterPath(path)
            shadow.translate(s.shadow * 1.2, s.shadow * 1.2)
            p.fillPath(shadow, QColor(0, 0, 0, 160))
        if s.outline > 0:
            pen = QPen(QColor(s.outline_color), s.outline * 0.9)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.strokePath(path, pen)
        p.fillPath(path, QColor(s.primary))
        p.end()


class StyleDialog(QDialog):
    """Modal dialog returning a ``StyleSpec`` through ``get_style()``."""

    def __init__(
        self, style: StyleSpec, zone_name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(trf('Style for "{}"', zone_name))
        ensure_app_stylesheet(self)
        self.setMinimumWidth(480)
        self._loading = True
        self._style = StyleSpec.from_dict(style.to_dict())
        self._build()
        self._load()
        self._loading = False
        self._sync_preview()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # ── Aegisub catalog ──────────────────────────────────────────────────
        top = QHBoxLayout()
        self._import_btn = QPushButton(tr("Import from Aegisub…"))
        self._import_btn.setToolTip(
            tr("Choose a style from your Aegisub catalogs (%APPDATA%\\Aegisub\\catalog)")
        )
        self._import_btn.clicked.connect(self._import_from_catalog)
        top.addWidget(self._import_btn)
        top.addStretch()
        root.addLayout(top)

        # ── Typography ───────────────────────────────────────────────────────
        g_font = QGroupBox(tr("Font"))
        form = QFormLayout(g_font)
        self._name = QLineEdit()
        self._name.setToolTip(tr("Style name as it will appear in Aegisub"))
        self._name.textChanged.connect(self._sync_preview)
        form.addRow(tr("Style name:"), self._name)

        self._font = QFontComboBox()
        self._font.currentFontChanged.connect(self._sync_preview)
        form.addRow(tr("Font:"), self._font)

        row = QHBoxLayout()
        self._size = QSpinBox()
        self._size.setRange(1, 500)
        self._size.setSuffix(" px")
        self._size.valueChanged.connect(self._sync_preview)
        self._bold = QCheckBox(tr("Bold"))
        self._bold.toggled.connect(self._sync_preview)
        self._italic = QCheckBox(tr("Italic"))
        self._italic.toggled.connect(self._sync_preview)
        row.addWidget(self._size)
        row.addWidget(self._bold)
        row.addWidget(self._italic)
        row.addStretch()
        form.addRow(tr("Size:"), row)
        root.addWidget(g_font)

        # ── Colors and outline ───────────────────────────────────────────────
        g_color = QGroupBox(tr("Color and border"))
        cform = QFormLayout(g_color)
        self._primary = ColorButton("#FFFFFF")
        self._primary.clicked.connect(self._sync_preview)
        cform.addRow(tr("Text color:"), self._primary)

        self._outline_color = ColorButton("#000000")
        self._outline_color.clicked.connect(self._sync_preview)
        cform.addRow(tr("Outline color:"), self._outline_color)

        widths = QHBoxLayout()
        self._outline = QDoubleSpinBox()
        self._outline.setRange(0, 20)
        self._outline.setSingleStep(0.5)
        self._outline.valueChanged.connect(self._sync_preview)
        self._shadow = QDoubleSpinBox()
        self._shadow.setRange(0, 20)
        self._shadow.setSingleStep(0.5)
        self._shadow.valueChanged.connect(self._sync_preview)
        widths.addWidget(QLabel(tr("Outline")))
        widths.addWidget(self._outline)
        widths.addWidget(QLabel(tr("Shadow")))
        widths.addWidget(self._shadow)
        widths.addStretch()
        cform.addRow(tr("Thickness:"), widths)
        root.addWidget(g_color)

        # ── Position ─────────────────────────────────────────────────────────
        g_pos = QGroupBox(tr("Position"))
        pos = QHBoxLayout(g_pos)

        grid_box = QVBoxLayout()
        grid_lbl = QLabel(tr("Alignment"))
        grid_lbl.setObjectName("Hint")
        grid_box.addWidget(grid_lbl)
        grid = QGridLayout()
        grid.setSpacing(3)
        self._align_group = QButtonGroup(self)
        self._align_group.setExclusive(True)
        # Numeric keypad layout: 7-8-9 at the top, 1-2-3 at the bottom.
        for row_i, values in enumerate(((7, 8, 9), (4, 5, 6), (1, 2, 3))):
            for col_i, value in enumerate(values):
                b = QPushButton(str(value))
                b.setCheckable(True)
                b.setFixedSize(QSize(34, 28))
                b.setToolTip(tr(ALIGNMENTS[value]))
                self._align_group.addButton(b, value)
                grid.addWidget(b, row_i, col_i)
        self._align_group.idClicked.connect(self._sync_preview)
        grid_box.addLayout(grid)
        pos.addLayout(grid_box)

        margins = QFormLayout()
        self._m_l = QSpinBox()
        self._m_r = QSpinBox()
        self._m_v = QSpinBox()
        for spin, label in (
            (self._m_l, tr("Left:")),
            (self._m_r, tr("Right:")),
            (self._m_v, tr("Vertical:")),
        ):
            spin.setRange(0, 10000)
            spin.setSuffix(" px")
            margins.addRow(label, spin)
        pos.addLayout(margins, 1)
        root.addWidget(g_pos)

        # ── Preview ──────────────────────────────────────────────────────────
        self._preview = StylePreview()
        root.addWidget(self._preview)
        hint = QLabel(
            tr("The preview uses a fixed size; the actual value is applied in video pixels.")
        )
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        root.addWidget(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText(tr("Save"))
        buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("Primary")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _load(self) -> None:
        s = self._style
        self._name.setText(s.name)
        self._font.setCurrentFont(QFont(s.font))
        self._size.setValue(s.size)
        self._bold.setChecked(s.bold)
        self._italic.setChecked(s.italic)
        self._primary.set_color(s.primary)
        self._outline_color.set_color(s.outline_color)
        self._outline.setValue(s.outline)
        self._shadow.setValue(s.shadow)
        button = self._align_group.button(s.alignment)
        if button is not None:
            button.setChecked(True)
        self._m_l.setValue(s.margin_l)
        self._m_r.setValue(s.margin_r)
        self._m_v.setValue(s.margin_v)

    def _collect(self) -> StyleSpec:
        # Return a new object: _load() emits change signals while populating widgets,
        # so mutating the original would overwrite not-yet-loaded fields with defaults.
        s = StyleSpec.from_dict(self._style.to_dict())
        s.name = self._name.text().strip() or "Dialogo"
        s.font = self._font.currentFont().family()
        s.size = self._size.value()
        s.bold = self._bold.isChecked()
        s.italic = self._italic.isChecked()
        s.primary = self._primary.color_hex()
        s.outline_color = self._outline_color.color_hex()
        s.outline = self._outline.value()
        s.shadow = self._shadow.value()
        checked = self._align_group.checkedId()
        s.alignment = checked if checked in ALIGNMENTS else 2
        s.margin_l = self._m_l.value()
        s.margin_r = self._m_r.value()
        s.margin_v = self._m_v.value()
        return s

    def _sync_preview(self, *_args) -> None:
        if self._loading:
            return
        self._preview.set_style(self._collect())

    def get_style(self) -> StyleSpec:
        return self._collect()

    # ── Aegisub catalog ──────────────────────────────────────────────────────
    def _import_from_catalog(self) -> None:
        from qiroocr.catalog_dialog import CatalogDialog

        dialog = CatalogDialog(self, current_name=self._style.ass_name())
        if not dialog.exec():
            return
        chosen = dialog.chosen_style()
        if chosen is None:
            return
        # Replace the entire style to preserve fields this dialog does not edit.
        self._style = chosen
        self._loading = True
        try:
            self._load()
        finally:
            self._loading = False
        self._sync_preview()
