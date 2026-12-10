"""Tests for opening generated .ass/.srt subtitles in the system default application."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtWidgets import QApplication, QMessageBox

from qiroocr.editor import SubtitleEditor
from qiroocr.main_window import MainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication(sys.argv)


def test_main_window_open_subtitle_bottom_bar_and_fallback() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ass = tmp_path / "episode.ass"
        ass.write_text("[Script Info]\n", encoding="utf-8")

        win = MainWindow(config_path=tmp_path / "cfg.json")
        win._last_written = [ass]
        win._update_open_sub_button()
        assert win._open_sub_btn.isEnabled() is True

        opened_urls: list[str] = []
        with patch("qiroocr.main_window.QDesktopServices.openUrl", side_effect=lambda u: opened_urls.append(u.toLocalFile()) or True):
            win._open_sub_btn.click()
        assert len(opened_urls) == 1
        assert Path(opened_urls[0]).resolve() == ass.resolve()

        if hasattr(os, "startfile"):
            started: list[str] = []
            with (
                patch("qiroocr.main_window.QDesktopServices.openUrl", return_value=False),
                patch("qiroocr.main_window.os.startfile", side_effect=lambda p: started.append(p)),
            ):
                win._open_sub_btn.click()
            assert len(started) == 1
            assert Path(started[0]).resolve() == ass.resolve()
        win.close()


def test_main_window_summary_dialog_open_subtitle_action() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ass = tmp_path / "out.ass"
        srt = tmp_path / "out.srt"
        ass.write_text("[Script Info]\n", encoding="utf-8")
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")

        win = MainWindow(config_path=tmp_path / "cfg.json")
        win._last_written = [ass, srt]
        opened: list[Path] = []

        captured_boxes: list[QMessageBox] = []
        orig_clicked = QMessageBox.clickedButton

        def fake_exec(self) -> int:
            captured_boxes.append(self)
            return 0

        def fake_clicked(self):
            for btn in self.buttons():
                if btn.text() == "Open .ass":
                    return btn
            return orig_clicked(self)

        with (
            patch.object(QMessageBox, "exec", new=fake_exec),
            patch.object(QMessageBox, "clickedButton", new=fake_clicked),
            patch.object(win, "_open_subtitle_file", side_effect=lambda p: opened.append(Path(p)) or True),
        ):
            win._show_summary_dialog("Done", {"detail": "Completed.", "files": [ass, srt]})

        assert len(captured_boxes) == 1
        assert opened == [ass]
        win.close()


def test_editor_open_subtitle_button_direct_and_signal() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        ass = tmp_path / "ed.ass"
        ass.write_text("[Script Info]\n", encoding="utf-8")

        ed = SubtitleEditor()
        assert ed._open_sub_btn.isEnabled() is False

        ed.set_subtitle_files([ass])
        assert ed._open_sub_btn.isEnabled() is True

        opened_urls: list[str] = []
        with patch("qiroocr.editor.QDesktopServices.openUrl", side_effect=lambda u: opened_urls.append(u.toLocalFile()) or True):
            ed._open_sub_btn.click()
        assert len(opened_urls) == 1
        assert Path(opened_urls[0]).resolve() == ass.resolve()

        requested: list[bool] = []
        ed.open_subtitle_requested.connect(lambda: requested.append(True))
        ass.unlink()
        ed._on_open_subtitle()
        assert requested == [True]
        ed.close()
