"""Tests for Workspace shared Settings, per-episode Signs panel, and extraction/CLI wiring."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from qiroocr.cli import run_cli
from qiroocr.config import AppConfig
from qiroocr.extraction.runner import ExtractionResult
from qiroocr.extraction.signs import SIGN_ZONE
from qiroocr.main_window import MainWindow
from qiroocr.models import ExtractedSub, Preset, Zone
from qiroocr.workers import ExtractWorker, ensure_signs_for_result
from qiroocr.workspace import Workspace


_APP = None


def _app() -> QApplication:
    global _APP
    _APP = QApplication.instance() or QApplication(sys.argv)
    return _APP


def test_single_settings_button_in_workspace_and_visible_standalone() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        mw = MainWindow(config_path=Path(tmp) / "cfg.json")
        mw.show()
        QApplication.processEvents()
        assert mw._settings_btn.isVisible() is True
        mw.close()

        ws = Workspace(config_path=Path(tmp) / "ws_cfg.json")
        ws.show()
        t1 = ws._make_tab(None)
        t2 = ws._make_tab(None)
        QApplication.processEvents()

        visible_settings = [
            b for b in ws.findChildren(QPushButton)
            if b.text() == "Settings" and b.isVisibleTo(ws)
        ]
        assert len(visible_settings) == 1
        assert visible_settings[0] is ws.settings_btn
        assert t1._settings_btn.isHidden() is True
        assert t2._settings_btn.isHidden() is True
        ws.close()


def test_workspace_settings_roundtrip_without_hanging() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ws = Workspace(config_path=Path(tmp) / "ws_cfg.json")
        ws.show()
        assert ws.tabs.count() == 0 and ws.settings_btn.isEnabled()
        ws.settings_btn.click()
        tab = ws.current_tab()
        assert ws.tabs.count() == 1 and tab is not None and tab._settings_page is not None
        tab._settings_page.cancelled.emit()
        QTest.qWait(100)
        assert ws.tabs.count() == 0
        ws.close()


def test_per_episode_signs_panel_and_isolation() -> None:
    _app()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg_p = Path(tmp) / "cfg.json"
        cfg = AppConfig.load(cfg_p)
        preset = cfg.add_preset("Serie", 1920, 1080)
        preset.zones.append(Zone(name="Dialogues", x=100, y=800, w=1700, h=150))
        cfg.save()

        mw = MainWindow(cfg=cfg)
        mw.show()
        zp = mw.zone_panel

        assert zp._signs_enabled.text() == "Look for signs in this episode"
        assert zp._signs_time_mode.itemText(0) == "Match global time"
        assert zp._signs_time_mode.itemText(1) == "Custom"
        assert zp._signs_times_row.isVisibleTo(zp) is False

        # Enabling signs and custom mode does not mutate existing presets.
        zones_before = [z.to_dict() for z in preset.zones]
        zp._signs_enabled.setChecked(True)
        zp._signs_time_mode.setCurrentIndex(1)
        QApplication.processEvents()
        assert zp._signs_times_row.isVisibleTo(zp) is True

        from PySide6.QtCore import QTime
        zp._signs_start.setTime(QTime(0, 1, 15))
        zp._signs_end.setTime(QTime(0, 2, 30))
        QApplication.processEvents()

        assert mw.cfg.signs["enabled"] is True
        assert mw.cfg.signs["time_mode"] == "custom"
        assert mw.cfg.signs["time_start"] == "00:01:15"
        assert mw.cfg.signs["time_end"] == "00:02:30"
        assert [z.to_dict() for z in preset.zones] == zones_before
        mw.close()

        # Tab isolation in Workspace (shared=False and shared=True).
        ws = Workspace(config_path=Path(tmp) / "ws_isolated.json")
        ws.shared.setChecked(False)
        t1 = ws._make_tab(None)
        t1.zone_panel._signs_enabled.setChecked(True)
        t1.zone_panel._signs_time_mode.setCurrentIndex(1)
        t2 = ws._make_tab(None)
        assert t1.episode_signs()["enabled"] is True
        assert t2.episode_signs()["enabled"] is False

        ws.shared.setChecked(True)
        t1.zone_panel._signs_enabled.setChecked(False)
        t2.zone_panel._signs_enabled.setChecked(True)
        assert t1.episode_signs()["enabled"] is False
        assert t2.episode_signs()["enabled"] is True
        ws.close()


def test_worker_and_cli_wire_signs_for_paddle_and_fast() -> None:
    _app()
    cfg = AppConfig()
    cfg.globals["engine"] = "fast"
    preset = Preset(name="P", zones=[Zone(name="D", x=10, y=200, w=300, h=60)])

    seen_calls: list[dict] = []

    def fake_scan(_vp, _info, _zones, c, _pool, progress=None, is_cancelled=None):
        seen_calls.append(dict(c.signs))
        return [
            ExtractedSub(
                zone_id=SIGN_ZONE, zone_name="Carteles", style_name="Carteles",
                frame_start=10, frame_end=20, text="玄铁宗", confidence=0.95, best_frame=12,
                event_kind="sign",
            )
        ]

    class DummyPool:
        def close(self):
            pass

    info = SimpleNamespace(fps=25.0, width=1280, height=720, num_frames=100, timeline=None)
    worker = ExtractWorker(
        "dummy.mp4", preset, cfg,
        signs_override={"enabled": True, "time_mode": "custom", "time_start": "00:00:05", "time_end": "00:00:15"},
    )
    assert worker._cfg.signs["enabled"] is True
    assert worker._cfg.signs["time_mode"] == "custom"
    assert worker._cfg.signs["time_start"] == "00:00:05"
    assert worker._cfg.signs["time_end"] == "00:00:15"

    res = ExtractionResult(info=info, by_zone={preset.zones[0].id: []})
    with (
        patch("qiroocr.extraction.pipeline.create_ocr_pool", return_value=DummyPool()),
        patch("qiroocr.extraction.sign_scanner.scan_signs_fast", side_effect=fake_scan),
    ):
        ensure_signs_for_result("dummy.mp4", res, preset, worker._cfg)
    assert len(seen_calls) == 1
    assert seen_calls[0]["time_mode"] == "custom"
    assert seen_calls[0]["time_start"] == "00:00:05"
    assert SIGN_ZONE in res.by_zone and len(res.by_zone[SIGN_ZONE]) == 1

    # Disabled for episode -> does not scan.
    res_off = ExtractionResult(info=info, by_zone={preset.zones[0].id: []})
    worker._cfg.signs["enabled"] = False
    with patch("qiroocr.extraction.sign_scanner.scan_signs_fast", side_effect=fake_scan):
        ensure_signs_for_result("dummy.mp4", res_off, preset, worker._cfg)
    assert len(seen_calls) == 1
    assert SIGN_ZONE not in res_off.by_zone

    # CLI flags propagate custom sign timing.
    captured_cfg = {}

    def fake_run_extraction(_video, _preset, cli_cfg, _progress, **_kw):
        captured_cfg["signs"] = dict(cli_cfg.signs)
        return ExtractionResult(info=info, by_zone={SIGN_ZONE: []})

    with (
        patch("qiroocr.cli.AppConfig.load", return_value=AppConfig()),
        patch("qiroocr.cli.run_extraction", side_effect=fake_run_extraction),
        patch("qiroocr.cli.write_outputs", return_value=[]),
    ):
        rc = run_cli([
            "--video", "x.mp4", "--signs-only",
            "--sign-time-mode", "custom", "--sign-start", "00:00:10", "--sign-end", "00:00:30",
        ])
    assert rc == 0
    assert captured_cfg["signs"]["enabled"] is True
    assert captured_cfg["signs"]["time_mode"] == "custom"
    assert captured_cfg["signs"]["time_start"] == "00:00:10"
    assert captured_cfg["signs"]["time_end"] == "00:00:30"
