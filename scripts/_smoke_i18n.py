import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qiroocr import i18n

i18n.load("es")
for s in ("Settings", "Extract", "Cancel", "Extraction complete", "Frames to skip:", "{} lines"):
    print(repr(s), "->", repr(i18n.tr(s)))
print(i18n.tr("12 lines"))
i18n.load("en")
print(i18n.tr("Settings"))

from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv[:1])
i18n.install("es")
from qiroocr.config import AppConfig
from qiroocr.settings_dialog import SettingsDialog

cfg = AppConfig.load()
d = SettingsDialog(cfg)
print("settings dialog ok:", d.windowTitle())
from qiroocr.main_window import MainWindow

w = MainWindow(cfg) if "cfg" in MainWindow.__init__.__code__.co_varnames else MainWindow()
print("main window ok:", w.windowTitle())
