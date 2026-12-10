"""Workspace HWND stability, embedded tab flags, and lazy startup import tests."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication

from qiroocr.main_window import MainWindow
from qiroocr.workspace import Workspace


def _app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv)


class _CloseHideCounter(QObject):
    def __init__(self) -> None:
        super().__init__()
        self.closes = 0
        self.hides = 0

    def eventFilter(self, obj, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Close:
            self.closes += 1
        elif etype == QEvent.Type.Hide:
            self.hides += 1
        return False


def test_workspace_add_episodes_preserves_hwnd_and_visibility() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ws = Workspace(config_path=tmp_path / "ws.json")
        ws.show()
        QApplication.processEvents()

        hwnd = int(ws.winId())
        counter = _CloseHideCounter()
        ws.installEventFilter(counter)

        opened_paths: list[str] = []

        def fake_load(self: MainWindow, path: str, asynchronous: bool = True) -> None:
            opened_paths.append(path)
            self._video_path = path
            self.video_changed.emit(path)

        with patch.object(MainWindow, "_load_video", fake_load):
            for idx in range(1, 4):
                tab = ws._make_tab(str(tmp_path / f"episode_{idx:02d}.mp4"))
                QApplication.processEvents()
                assert int(ws.winId()) == hwnd
                assert ws.isVisible() is True
                assert counter.closes == 0
                assert counter.hides == 0
                assert tab.parent() is not None
                assert not tab.isWindow()
                assert not bool(tab.windowFlags() & Qt.WindowType.Window)

        assert ws.tabs.count() == 3
        assert len(opened_paths) == 3
        ws.removeEventFilter(counter)
        ws.close()


def test_workspace_startup_keeps_heavy_backends_lazy() -> None:
    code = """
import json
import os
import sys
import tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, %r)
from PySide6.QtWidgets import QApplication
import qiroocr.workspace as ws_mod
from qiroocr.workspace import Workspace
app = QApplication.instance() or QApplication([])
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    w = Workspace(config_path=tmp + "/cfg.json")
    w.show()
    app.processEvents()
    heavy = sorted(m for m in ("cv2", "av", "onnxruntime", "paddle", "paddleocr", "torch") if m in sys.modules)
    w.close()
print(json.dumps({"heavy": heavy}))
""" % str(SRC)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    import json

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["heavy"] == [], f"Unexpected eager heavy imports: {payload['heavy']}"
