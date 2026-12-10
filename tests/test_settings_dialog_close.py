"""Regression test verifying SettingsDialog.reject() and close() do not recurse."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog

from qiroocr import i18n
from qiroocr.config import AppConfig
from qiroocr.settings_dialog import SettingsDialog


def test_settings_dialog_reject_and_close(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    i18n.install("en")
    cfg = AppConfig.load(tmp_path / "cfg.json")
    dlg = SettingsDialog(cfg)
    dlg.show()
    app.processEvents()
    dlg.reject()
    assert dlg.result() == QDialog.DialogCode.Rejected
    dlg.show()
    app.processEvents()
    dlg.close()
    assert dlg.result() == QDialog.DialogCode.Rejected
