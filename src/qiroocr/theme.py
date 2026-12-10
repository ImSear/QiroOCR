"""QiroOCR visual identity: colour palette and the application style sheet.

The palette follows the brand kit in ``brand/`` (``BRAND.md`` and ``tokens.json``): a neutral graphite
surface scale, one amber accent for interaction and a green for success. All colour lives in
this module; widgets should not hard-code colours.
"""
from __future__ import annotations

from pathlib import Path

C = {
    # Surfaces, darkest to lightest.
    "canvas": "#0a0a0b",      # video canvas
    "input": "#131315",       # editable fields
    "bg": "#18181a",          # window background
    "dialog": "#1c1c1f",      # dialogs, menus and tooltips
    "panel": "#212125",       # panels, cards and idle buttons
    "panel_hi": "#2b2b30",    # hover
    # Lines.
    "border": "#2f2f35",
    "border_hi": "#47474f",
    # Text.
    "text": "#ececee",
    "muted": "#a0a0a8",
    "faint": "#6d6d75",
    "disabled": "#55555c",
    "disabled_bg": "#161618",
    # Interaction.
    "accent": "#f0b429",      # focus, selection marks, links
    "accent_hi": "#ffc94d",
    "primary": "#f0b429",     # primary action (white text passes AA contrast)
    "primary_hi": "#ffc94d",
    "on_primary": "#17140c",  # text on amber surfaces
    "selection": "#4d3d14",
    # Status.
    "success": "#5cc489",
    "danger": "#e5484d",
    "danger_hi": "#c93a3f",
    "warn": "#f5b93a",
    "info": "#8fb3d1",
    # Table row backgrounds by OCR confidence.
    "row_ok": "#1a2a20",
    "row_warn": "#33290f",
    "row_bad": "#3a1d20",
}

_UI = (Path(__file__).resolve().parent / "assets" / "ui").as_posix()


def _icon(name: str) -> str:
    return f"url({_UI}/{name}.svg)"


STYLESHEET = f"""
QMainWindow, QWidget#Central {{ background: {C['bg']}; }}
QDialog {{ background: {C['dialog']}; color: {C['text']}; }}
QWidget {{ font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 12px;
    color: {C['text']}; }}

QLabel {{ color: {C['muted']}; background: transparent; }}
QLabel#Title {{ color: {C['text']}; font-size: 15px; font-weight: 600; }}
QLabel#Heading {{ color: {C['muted']}; font-size: 10px; font-weight: 700;
    letter-spacing: 1.2px; }}
QLabel#Hint {{ color: {C['faint']}; font-size: 11px; }}
QLabel#Mono {{ font-family: "Cascadia Mono", "Consolas", monospace; color: {C['accent_hi']}; }}
QLabel#Status {{ color: {C['text']}; }}
QLabel#StatusWarn {{ color: {C['warn']}; }}
QLabel#StatusError {{ color: {C['danger']}; }}
QLabel#StatusOk {{ color: {C['success']}; }}

QPushButton {{ background: {C['panel']}; color: {C['text']};
    border: 1px solid {C['border']}; border-radius: 6px; padding: 5px 12px; }}
QPushButton:hover {{ background: {C['panel_hi']}; border-color: {C['border_hi']}; }}
QPushButton:pressed {{ background: {C['border']}; }}
QPushButton:focus {{ border-color: {C['accent']}; }}
QPushButton:disabled {{ color: {C['disabled']}; background: {C['disabled_bg']};
    border-color: {C['disabled_bg']}; }}
QPushButton#Primary {{ background: {C['primary']}; border-color: {C['primary']};
    color: {C['on_primary']}; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {C['primary_hi']}; border-color: {C['primary_hi']}; }}
QPushButton#Primary:disabled {{ background: {C['disabled_bg']}; border-color: {C['disabled_bg']};
    color: {C['disabled']}; }}
QPushButton#Danger {{ background: {C['danger']}; border-color: {C['danger']};
    color: #ffffff; font-weight: 600; }}
QPushButton#Danger:hover {{ background: {C['danger_hi']}; border-color: {C['danger_hi']}; }}
QPushButton#Danger:disabled {{ background: {C['disabled_bg']}; border-color: {C['disabled_bg']};
    color: {C['disabled']}; }}
QPushButton#Icon {{ padding: 3px 7px; min-width: 0; background: transparent;
    border-color: transparent; color: {C['muted']}; }}
QPushButton#Icon:hover {{ background: {C['panel_hi']}; color: {C['text']};
    border-color: {C['border']}; }}
QPushButton:checked {{ background: {C['primary']}; border-color: {C['primary']};
    color: {C['on_primary']}; font-weight: 600; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTimeEdit, QPlainTextEdit, QTextEdit {{
    background: {C['input']}; color: {C['text']}; border: 1px solid {C['border']};
    border-radius: 6px; padding: 4px 8px; selection-background-color: {C['selection']}; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover, QTimeEdit:hover {{
    border-color: {C['border_hi']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QTimeEdit:focus,
QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {C['accent']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled,
QTimeEdit:disabled {{ background: {C['disabled_bg']}; color: {C['disabled']}; }}

QSpinBox, QDoubleSpinBox, QTimeEdit {{ padding: 4px 2px 4px 6px; }}
QTimeEdit {{ font-size: 11px; }}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QComboBox::down-arrow {{ image: {_icon('chevron-down')}; width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {C['dialog']}; color: {C['text']};
    border: 1px solid {C['border_hi']}; selection-background-color: {C['selection']};
    outline: 0; padding: 3px; }}

QSpinBox::up-button, QDoubleSpinBox::up-button, QTimeEdit::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button, QTimeEdit::down-button {{
    background: transparent; border: 0; width: 15px; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QTimeEdit::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover,
QTimeEdit::down-button:hover {{ background: {C['panel_hi']}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QTimeEdit::up-arrow {{
    image: {_icon('chevron-up')}; width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow, QTimeEdit::down-arrow {{
    image: {_icon('chevron-down')}; width: 10px; height: 10px; }}

QCheckBox, QRadioButton {{ color: {C['text']}; spacing: 8px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px;
    border: 1px solid {C['border_hi']}; border-radius: 4px; background: {C['input']}; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {C['accent']}; }}
QCheckBox::indicator:checked {{ background: {C['primary']}; border-color: {C['primary']};
    image: {_icon('check')}; }}
QCheckBox::indicator:disabled {{ background: {C['disabled_bg']}; border-color: {C['border']}; }}
/* A checked but disabled box must still look checked, otherwise the setting reads as off.
   It comes after :disabled because the last rule wins at equal specificity. */
QCheckBox::indicator:checked:disabled {{ background: {C['primary']};
    border-color: {C['primary']}; image: {_icon('check')}; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QRadioButton::indicator:checked {{ background: {C['primary']}; border-color: {C['primary']};
    image: {_icon('radio-dot')}; }}
QRadioButton::indicator:checked:disabled {{ background: {C['primary']};
    border-color: {C['primary']}; image: {_icon('radio-dot')}; }}

QSlider::groove:horizontal {{ height: 4px; background: {C['border']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {C['primary']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; background: {C['text']};
    border: 2px solid {C['primary']}; border-radius: 9px; margin: -7px 0; }}
QSlider::handle:horizontal:hover {{ background: {C['accent_hi']}; }}
QSlider::groove:horizontal:disabled {{ background: {C['disabled_bg']}; }}
QSlider::handle:horizontal:disabled {{ background: {C['disabled']}; border-color: {C['disabled']}; }}

QProgressBar {{ background: {C['disabled_bg']}; border: 1px solid {C['border']};
    border-radius: 6px; text-align: center; color: {C['text']}; height: 18px; }}
QProgressBar::chunk {{ background: {C['primary']}; border-radius: 5px; }}

QGroupBox {{ border: 1px solid {C['border']}; border-radius: 8px; margin-top: 10px;
    padding: 10px; color: {C['muted']}; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px;
    color: {C['muted']}; }}

QTabWidget::pane {{ border: 1px solid {C['border']}; border-radius: 8px;
    background: {C['bg']}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {C['muted']}; padding: 6px 14px;
    border: 1px solid transparent; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {C['text']}; border-bottom-color: {C['accent']};
    font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {C['text']}; }}

QTableWidget {{ background: {C['bg']}; color: {C['text']}; gridline-color: {C['border']};
    border: 1px solid {C['border']}; border-radius: 6px;
    selection-background-color: {C['selection']}; selection-color: {C['text']}; }}
QTableWidget::item {{ padding: 3px 6px; }}
QHeaderView::section {{ background: {C['panel']}; color: {C['muted']}; border: 0;
    border-right: 1px solid {C['border']}; border-bottom: 1px solid {C['border']};
    padding: 5px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {C['panel']}; border: 0; }}

QListWidget {{ background: {C['bg']}; border: 1px solid {C['border']}; border-radius: 8px;
    outline: 0; }}
QListWidget::item {{ padding: 7px 9px; border-radius: 6px; color: {C['text']}; }}
QListWidget::item:selected {{ background: {C['selection']}; }}
QListWidget::item:hover:!selected {{ background: {C['panel']}; }}
QListWidget#SettingsNav {{ background: transparent; border: none; border-right: 1px solid {C['border']};
    border-radius: 0; outline: none; padding: 2px 8px 2px 0; }}
QListWidget#SettingsNav::item {{ padding: 9px 12px; margin: 1px 0; font-size: 13px; color: {C['muted']}; }}
QListWidget#SettingsNav::item:hover:!selected {{ background: {C['panel']}; color: {C['text']}; }}
QListWidget#SettingsNav::item:selected {{ background: {C['panel']}; color: {C['accent']};
    font-weight: 600; }}

QScrollArea {{ background: transparent; border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {C['border_hi']}; border-radius: 5px;
    min-height: 28px; margin: 1px; }}
QScrollBar::handle:vertical:hover {{ background: {C['faint']}; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {C['border_hi']}; border-radius: 5px;
    min-width: 28px; margin: 1px; }}
QScrollBar::handle:horizontal:hover {{ background: {C['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {C['border']}; }}
QSplitter::handle:horizontal {{ width: 2px; }}
QSplitter::handle:vertical {{ height: 2px; }}
QSplitter::handle:hover {{ background: {C['accent']}; }}

QToolTip {{ background: {C['dialog']}; color: {C['text']};
    border: 1px solid {C['border_hi']}; padding: 5px 8px; border-radius: 6px; }}
QMenu {{ background: {C['dialog']}; color: {C['text']}; border: 1px solid {C['border_hi']};
    border-radius: 8px; padding: 5px; }}
QMenu::item {{ padding: 6px 24px; border-radius: 5px; }}
QMenu::item:selected {{ background: {C['selection']}; }}
QMenu::separator {{ height: 1px; background: {C['border']}; margin: 4px 8px; }}

QFrame#Card {{ background: {C['panel']}; border: 1px solid {C['border']};
    border-radius: 8px; }}
QFrame#CardSelected {{ background: {C['panel_hi']}; border: 1px solid {C['accent']};
    border-radius: 8px; }}
QFrame#Separator {{ background: {C['border']}; max-height: 1px; border: 0; }}
QWidget#Toolbar {{ background: {C['panel']}; border: 1px solid {C['border']};
    border-radius: 8px; }}
QWidget#Inspector {{ background: {C['panel']}; border: 1px solid {C['border']};
    border-radius: 8px; }}
QWidget#Results {{ background: transparent; }}
QHeaderView, QScrollArea, QScrollArea > QWidget > QWidget {{ background-color: {C['panel']}; }}
"""


def ensure_app_stylesheet(widget=None) -> None:
    """Apply STYLESHEET once on QApplication to avoid re-parsing QSS per window."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None:
        if not app.styleSheet():
            app.setStyleSheet(STYLESHEET)
        return
    if widget is not None:
        widget.setStyleSheet(STYLESHEET)


def apply(widget) -> None:
    """Apply the application style sheet to a window or dialog."""
    ensure_app_stylesheet(widget)

# Numeric fields without arrows (zones, segment times). `setButtonSymbols(NoButtons)` is avoided:
# with a style sheet, Qt 6.12 leaves the field blank, so the button width is zeroed instead.
NO_ARROWS = ("QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 0px; min-width: 0px; max-width: 0px; height: 0px; border: none; margin: 0; padding: 0; background: transparent; image: none; subcontrol-origin: padding; }"
    " QAbstractSpinBox { padding: 4px 6px; }")
