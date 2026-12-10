"""Tests for fast CPU automatic dialogue zone detection and UI/CLI wiring."""
from __future__ import annotations

import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtWidgets import QApplication

from qiroocr.extraction.auto_zone import detect_dialogue_zones
from qiroocr.models import Preset, Zone
from qiroocr.zone_panel import ZonePanel


def _make_video(
    path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    frames: int = 40,
    fps: int = 25,
    sub_y: int = 605,
    sub_h: int = 46,
    watermark: bool = True,
    blank: bool = False,
) -> None:
    import av
    import cv2

    with av.open(str(path), "w") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, fps)
        for idx in range(frames):
            img = np.full((height, width, 3), 24, dtype=np.uint8)
            if not blank:
                if watermark:
                    # Persistent static corner logo top-left.
                    cv2.rectangle(img, (24, 24), (160, 64), (220, 220, 220), -1)
                    cv2.putText(
                        img,
                        "LOGO",
                        (34, 54),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (20, 20, 20),
                        2,
                    )
                if 4 <= idx <= frames - 4:
                    # Vary subtitle strokes horizontally/textually per segment.
                    txt = f"DIALOGUE LINE {idx // 4}"
                    cv2.putText(
                        img,
                        txt,
                        (width // 2 - 220, sub_y + sub_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.1,
                        (250, 250, 250),
                        3,
                    )
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = idx
            frame.time_base = Fraction(1, fps)
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_detect_dialogue_zone_covers_subtitles_and_ignores_watermark() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "sub_and_logo.mp4"
        _make_video(vp, width=1280, height=720, frames=50, sub_y=600, sub_h=48, watermark=True)
        zones = detect_dialogue_zones(vp, sample_count=16, device="cpu")
        assert len(zones) == 1
        z = zones[0]
        assert z.name == "Dialogues"
        assert 0 <= z.x < z.x + z.w <= 1280
        assert 0 <= z.y < z.y + z.h <= 720
        # Must cover the horizontal center subtitle band and exclude top-left corner logo.
        assert z.y <= 600 and z.y + z.h >= 640
        assert z.y > 100
        assert z.w >= int(1280 * 0.78)


def test_detect_dialogue_zone_empty_video_and_cancel() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "blank.mp4"
        _make_video(vp, frames=20, blank=True)
        assert detect_dialogue_zones(vp, sample_count=8, device="cpu") == []

        with pytest.raises(InterruptedError):
            detect_dialogue_zones(vp, sample_count=8, device="cpu", is_cancelled=lambda: True)


def test_zone_panel_auto_detect_button_and_cli_flag() -> None:
    QApplication.instance() or QApplication(sys.argv)
    panel = ZonePanel()
    clicked: list[bool] = []
    panel.auto_detect_requested.connect(lambda: clicked.append(True))
    assert panel._auto_btn.text() == "Auto-detect"
    panel._auto_btn.click()
    assert clicked == [True]
    panel.set_enabled_actions(False)
    assert panel._auto_btn.isEnabled() is False
    panel.set_enabled_actions(True)
    assert panel._auto_btn.isEnabled() is True

    from qiroocr.cli import run_cli
    from qiroocr.config import AppConfig

    detected = [Zone(name="Dialogues", x=100, y=540, w=1080, h=140)]
    seen_presets: list[Preset] = []

    class FakeResult:
        subs = []
        reports = []
        lens_note = ""
        elapsed = 0.2
        phase_times = {}

        def total(self) -> int:
            return 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = AppConfig.load(Path(tmp) / "cfg.json")
        with (
            patch("qiroocr.config.AppConfig.load", return_value=cfg),
            patch("qiroocr.extraction.auto_zone.detect_dialogue_zones", return_value=detected) as mock_det,
            patch("qiroocr.cli.run_extraction", side_effect=lambda _v, preset, *_a, **_kw: seen_presets.append(preset) or FakeResult()),
            patch("qiroocr.extraction.sign_scanner.ensure_signs_for_result", return_value=None),
            patch("qiroocr.cli.write_outputs", return_value=[]),
        ):
            rc = run_cli(["--video", "sample.mp4", "--auto-zone", "--no-lens"])
    assert rc == 0
    mock_det.assert_called_once()
    assert len(seen_presets) == 1
    assert seen_presets[0].name == "Auto"
    assert len(seen_presets[0].zones) == 1
