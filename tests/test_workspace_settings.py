"""Settings opened from the workspace with no video loaded."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qiroocr.workspace import Workspace

FAILURES: list[str] = []


def check(name: str, ok: bool) -> None:
    print(("  OK    " if ok else "  FAIL  ") + name)
    if not ok:
        FAILURES.append(name)
    if "pytest" in sys.modules:
        assert ok, name


def test_settings_without_video() -> None:
    ws = Workspace()
    ws.show()
    check("with no tabs, Settings button is enabled", ws.tabs.count() == 0 and ws.settings_btn.isEnabled())
    ws.settings_btn.click()
    tab = ws.current_tab()
    check("opens an empty tab with the Settings page", ws.tabs.count() == 1 and tab._settings_page is not None)
    tab._settings_page.cancelled.emit()
    QTest.qWait(200)
    check("closing Settings closes the empty tab", ws.tabs.count() == 0)
    ws.close()


def test_settings_in_existing_tab() -> None:
    ws = Workspace()
    ws.show()
    tab = ws._make_tab(None)
    ws.settings_btn.click()
    check("does not create a second tab when one is open", ws.tabs.count() == 1 and tab._settings_page is not None)
    tab._settings_page.cancelled.emit()
    QTest.qWait(200)
    check("existing tab stays open after closing Settings", ws.tabs.count() == 1)
    ws.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    test_settings_without_video()
    test_settings_in_existing_tab()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)