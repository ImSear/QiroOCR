"""Tests for the fast local signs engine (vertical rotation, multi-column cards,
watermark/dialogue-exclusion filtering, \\an1..9 alignment, and CLI/UI).
"""
from __future__ import annotations

import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from types import SimpleNamespace

from qiroocr.cli import _build_parser
from qiroocr.config import AppConfig
from qiroocr.extraction.paddle_runner import FastCpuOcr
from qiroocr.extraction.sign_gate import MODEL_PATH, SignGatekeeper, gate_available, heatmap_rois
from qiroocr.extraction.sign_scanner import _box_in_dialogue, filter_sign_tracks, scan_signs_fast
from qiroocr.extraction.signs import _join_lines, format_card_lines
from qiroocr.extraction.writer import _simple_sign
from qiroocr.models import ExtractedSub


def test_predict_signs_rotates_vertical_and_picks_best_orientation():
    ocr = FastCpuOcr.__new__(FastCpuOcr)
    ocr.backend = "onnx-cpu"
    ocr._infer_lock = threading.Lock()
    ocr.det_batch_size = 16
    ocr.rec_batch_size = 32

    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # Mark left half to distinguish CCW rotation (landscape w > h) from raw vertical (h > w).
    vert_poly = [[100.0, 40.0], [150.0, 40.0], [150.0, 260.0], [100.0, 260.0]]  # 50x220 -> bh/bw = 4.4 > 1.7
    semi_vert_poly = [[240.0, 80.0], [300.0, 80.0], [300.0, 170.0], [240.0, 170.0]]  # 60x90 -> ratio = 1.5 (1.25..1.7)
    horiz_poly = [[40.0, 300.0], [240.0, 300.0], [240.0, 336.0], [40.0, 336.0]]  # 200x36 -> horizontal

    ocr.det = type("FakeDet", (), {
        "predict": staticmethod(lambda imgs, **_kw: [{"dt_polys": [vert_poly, semi_vert_poly, horiz_poly]} for _ in imgs])
    })()

    seen_shapes = []

    def fake_rec(crops):
        out = []
        for c in crops:
            h, w = c.shape[:2]
            seen_shapes.append((h, w))
            # Rotated CCW becomes horizontal (h in 50..80); raw horizontal has h=36.
            if w > h and 50 <= h <= 80:
                out.append({"rec_text": "云海西域" if w > 180 else "天河", "rec_score": 0.99})
            elif h > w:
                out.append({"rec_text": "医", "rec_score": 0.40})
            else:
                out.append({"rec_text": "第一百集", "rec_score": 0.98})
        return out

    ocr.rec = type("FakeRec", (), {"predict": staticmethod(fake_rec)})()
    rows = ocr.predict_signs([img])[0]
    assert len(rows) == 3
    texts = [r[1][0] for r in rows]
    scores = [r[1][1] for r in rows]
    assert texts == ["云海西域", "天河", "第一百集"]
    assert all(s >= 0.98 for s in scores)
    # 1 CCW (vert_poly) + 2 (raw+ccw for semi_vert) + 1 raw (horiz_poly) = 4 crops in one batch.
    assert len(seen_shapes) == 4


def test_join_lines_groups_multicolumn_vertical_cards_and_splits_far_ones():
    # Right card: "主角分身" (width 52, larger) + "筑基初期" (width 40, smaller)
    t_box = [[1560.0, 135.0], [1612.0, 135.0], [1612.0, 305.0], [1560.0, 305.0]]
    d_box = [[1504.0, 135.0], [1544.0, 135.0], [1544.0, 296.0], [1504.0, 296.0]]
    # Separate simultaneous sign on the left side of the screen (far away)
    far_box = [[120.0, 200.0], [170.0, 200.0], [170.0, 360.0], [120.0, 360.0]]

    groups = _join_lines([(d_box, ("筑基初期", 0.96)), (t_box, ("主角分身", 0.99)), (far_box, ("天河", 0.95))])
    assert len(groups) == 2
    card_grp = max(groups, key=len)
    txt, has_desc = format_card_lines(card_grp)
    assert txt == "主角分身\n筑基初期" and has_desc is True


def test_filter_sign_tracks_removes_watermarks_credits_and_non_cjk():
    def mk(text, y0, y1, start, end, conf=0.95, cands=2, track=None):
        boxes = [[[40.0, float(y0)], [220.0, float(y0)], [220.0, float(y1)], [40.0, float(y1)]]]
        return ExtractedSub(
            zone_id="__automatic_signs__", zone_name="Carteles", style_name="Carteles",
            frame_start=start, frame_end=end, text=text, confidence=conf, best_frame=start,
            boxes=boxes, event_kind="sign",
            candidates=[{"text": text, "frame": start + i, "confidence": conf} for i in range(cands)],
            track=track or [],
        )

    wm = mk("腾讯视频", 20, 60, 0, 500)
    corner_bug = mk("全网独播", 25, 55, 0, 400)
    english_noise = mk("MV", 300, 350, 100, 120)
    fleeting_noise = mk("一", 300, 340, 200, 200, conf=0.76, cands=1)
    scrolling_credit = mk("制片人", 650, 690, 800, 820, track=[{"frame": 800, "x": 100, "y": 650}, {"frame": 820, "x": 100, "y": 590}])
    real_card = mk("天河\n云海西域", 200, 420, 300, 380, conf=0.98, cands=3)

    kept = filter_sign_tracks(
        [wm, corner_bug, english_noise, fleeting_noise, scrolling_credit, real_card],
        width=1920, height=1080, fps=25.0, total_scan_frames=30000, lang="ch",
        signs_cfg={"chinese_only": True, "filter_watermarks": True},
    )
    assert [s.text for s in kept] == ["天河\n云海西域"]


def test_dialogue_zone_exclusion_geometry():
    dlg_rects = [(326, 693, 1584, 808)]
    assert _box_in_dialogue((500, 720, 900, 775), dlg_rects) is True
    assert _box_in_dialogue((150, 260, 215, 450), dlg_rects) is False


def test_simple_sign_alignment_tags_and_legacy_parity():
    s_top_left = ExtractedSub(
        zone_id="__automatic_signs__", zone_name="Carteles", style_name="Carteles",
        frame_start=100, frame_end=150, text="天妖子\n天尊初期", confidence=0.98, best_frame=100,
        boxes=[[[120.0, 220.0], [220.0, 220.0], [220.0, 560.0], [120.0, 560.0]]],
        event_kind="sign", position=[120.0, 220.0],
        validation={"sign_desc": True, "sign_align": 7},
    )
    line = _simple_sign(s_top_left, [s_top_left], 25.0, 1920, 40)
    assert line.startswith(r"{\an7\pos(120,220)}天妖子\N{\fs40}天尊初期")

    s_legacy = ExtractedSub(
        zone_id="__automatic_signs__", zone_name="Carteles", style_name="Carteles",
        frame_start=100, frame_end=150, text="牌", confidence=0.98, best_frame=100,
        boxes=[[[100.0, 100.0], [140.0, 100.0], [140.0, 140.0], [100.0, 140.0]]],
        event_kind="sign", position=[100.0, 100.0],
    )
    assert _simple_sign(s_legacy, [s_legacy], 25.0, 1920, 40) == r"{\an1}牌"


def test_cli_and_settings_sign_controls(tmp_path=None):
    args = _build_parser().parse_args([
        "--video", "x.mp4", "--signs", "--sign-interval", "0.5", "--signs-only",
        "--sign-time-mode", "custom", "--sign-start", "00:01:00", "--sign-end", "00:02:30",
    ])
    assert args.signs is True and args.signs_only is True and abs(args.sign_interval - 0.5) < 1e-9
    assert args.sign_time_mode == "custom"
    assert args.sign_start == "00:01:00" and args.sign_end == "00:02:30"

    cfg_path = Path(tempfile.mkdtemp()) / "config.json"
    cfg = AppConfig.load(cfg_path)
    assert cfg.signs.get("fast_scan") is True
    assert cfg.signs.get("chinese_only") is True
    assert cfg.signs.get("filter_watermarks") is True
    assert cfg.signs.get("time_mode") == "global"

    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from qiroocr.main_window import MainWindow
    from qiroocr.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    dlg = SettingsDialog(cfg)
    assert not hasattr(dlg, "_signs_fast")
    assert not hasattr(dlg, "_signs_on")
    dlg.close()

    win = MainWindow(cfg=cfg)
    zp = win.zone_panel
    assert zp._signs_enabled.text() == "Look for signs in this episode"
    assert zp._signs_time_mode.itemText(0) == "Match global time"
    assert zp._signs_time_mode.itemText(1) == "Custom"
    zp._signs_enabled.setChecked(True)
    zp._signs_time_mode.setCurrentIndex(1)
    assert win.cfg.signs["enabled"] is True
    assert win.cfg.signs["time_mode"] == "custom"
    win.close()


def test_resolve_scan_spans_respects_enabled_and_custom_times():
    from qiroocr.extraction.sign_scanner import _resolve_scan_spans
    info = SimpleNamespace(fps=25.0, num_frames=1000, width=1280, height=720, timeline=None)

    # Disabled signs -> no spans
    assert _resolve_scan_spans(info, [], {"signs": {"enabled": False}}) == []

    # Global timing mode -> uses global start/end
    spans_global = _resolve_scan_spans(
        info, [],
        {
            "time_start": "00:00:04",
            "time_end": "00:00:12",
            "signs": {"enabled": True, "time_mode": "global", "time_start": "00:00:20", "time_end": "00:00:30"},
        },
    )
    assert spans_global == [(100, 300)]

    # Custom timing mode -> uses signs.time_start / signs.time_end
    spans_custom = _resolve_scan_spans(
        info, [],
        {
            "time_start": "00:00:04",
            "time_end": "00:00:12",
            "signs": {"enabled": True, "time_mode": "custom", "time_start": "00:00:20", "time_end": "00:00:30"},
        },
    )
    assert spans_custom == [(500, 750)]


def test_heatmap_rois_and_dialogue_clipping():
    hm = np.zeros((12, 20), dtype=np.float32)
    # Top-right sign and another near the dialogue band
    hm[2:4, 15:17] = 0.88
    hm[7:9, 8:11] = 0.72
    dlg_rects = [(320, 700, 1600, 810)]
    rois = heatmap_rois(hm, 1920, 818, dlg_rects, thresh=0.35)
    assert len(rois) == 2
    for _x0, _y0, _x1, y1 in rois:
        assert y1 <= 700


def test_neural_gate_fallback_when_disabled():
    class FakeCap:
        def __init__(self, *_a, **_kw):
            self.cur = 0
            self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        def get(self, p):
            return 1280 if p == 3 else (720 if p == 4 else 0)
        def set(self, _p, v):
            self.cur = int(v)
        def read(self):
            return True, self.frame.copy()
        def read_crop(self, x, y, w, h):
            return True, self.frame[y:y+h, x:x+w].copy()
        def release(self):
            pass

    class FakePool:
        def batch_signs(self, _lang, imgs, **_kw):
            # Simula un cartel estable «天妖子» en frames 10..35
            poly = [[100.0, 120.0], [160.0, 120.0], [160.0, 320.0], [100.0, 320.0]]
            return [[(poly, ("天妖子", 0.97))] for _ in imgs]

    import qiroocr.extraction.sign_scanner as ss
    old_cap = ss.AvCapture
    ss.AvCapture = FakeCap
    try:
        info = SimpleNamespace(fps=25.0, num_frames=50, width=1280, height=720, timeline=None)
        cfg = {
            "lang": "ch",
            "signs": {
                "enabled": True,
                "fast_scan": True,
                "use_neural_gate": False,
                "scan_interval_s": 0.4,
                "min_duration_s": 0.25,
                "min_confidence": 0.75,
                "native_roi_reocr": False,
            },
        }
        subs = scan_signs_fast("dummy.mp4", info, [], cfg, FakePool())
        assert len(subs) == 1
        assert subs[0].text == "天妖子"
        assert subs[0].validation.get("local_fast_sign") is True
    finally:
        ss.AvCapture = old_cap


def test_sign_gatekeeper_predict_batch_and_cpu_only():
    if not gate_available():
        return
    gate = SignGatekeeper({"device": "cpu", "ocr_onnx_device": "cpu"}, model_path=MODEL_PATH)
    assert gate.provider == "CPUExecutionProvider"
    probs, hms = gate.predict_batch([np.zeros((192, 320, 3), dtype=np.uint8), np.full((192, 320, 3), 255, dtype=np.uint8)])
    assert probs.shape == (2,)
    assert hms.shape == (2, 12, 20)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


if __name__ == "__main__":
    tests = [
        test_predict_signs_rotates_vertical_and_picks_best_orientation,
        test_join_lines_groups_multicolumn_vertical_cards_and_splits_far_ones,
        test_filter_sign_tracks_removes_watermarks_credits_and_non_cjk,
        test_dialogue_zone_exclusion_geometry,
        test_simple_sign_alignment_tags_and_legacy_parity,
        test_cli_and_settings_sign_controls,
        test_resolve_scan_spans_respects_enabled_and_custom_times,
        test_heatmap_rois_and_dialogue_clipping,
        test_neural_gate_fallback_when_disabled,
        test_sign_gatekeeper_predict_batch_and_cpu_only,
    ]
    for fn in tests:
        fn()
        print(f"OK  {fn.__name__}")
    print(f"{len(tests)}/{len(tests)} local sign tests passed")
