"""Tests for QiroJudge Vision ONNX, fast playback/canvas, and UI responsiveness."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _make_text_clip(path: Path, frames: int = 30, fps: float = 25.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for i in range(frames):
        frame = np.full((360, 640, 3), 24, dtype=np.uint8)
        if 8 <= i <= 20:
            cv2.putText(frame, f"Sub {i}", (180, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def test_qiro_judge_vision_model_and_probe() -> None:
    from qiroocr.validation.client import backend_of, model_signature, validation_client
    from qiroocr.validation.requirements import check_model, passed

    assert backend_of({"backend": "qirojudge"}) == "qirojudge"
    assert backend_of({"backend": "auto"}) == "qirojudge"
    sig = model_signature({"backend": "qirojudge"})
    assert sig.startswith("") and len(sig) >= 16

    with tempfile.TemporaryDirectory() as tmp:
        client = validation_client({"backend": "qirojudge", "cache_dir": tmp})
        assert client.ping().startswith("QiroJudge-Vision-v")

        res = check_model({"backend": "qirojudge", "cache_dir": tmp})
        assert passed(res), f"QiroJudge probe failed: {res}"

        # Mixed batch: English text vs blank black frame.
        blank = np.zeros((96, 384, 3), dtype=np.uint8)
        txt = np.full((96, 384, 3), 20, dtype=np.uint8)
        cv2.putText(txt, "Chapter 12", (80, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        decs = client.inspect_batch([
            (blank, ["幽冥殿"], "ch"),
            (txt, ["Wrong", "Chapter 12"], "en"),
        ])
        assert len(decs) == 2
        assert decs[0]["kind"] == "empty" and decs[0]["has_text"] < 0.4 and decs[0]["text"] == ""
        assert decs[1]["has_text"] >= 0.5 and decs[1]["text"] != ""
        assert "language_probabilities" in decs[1]

        preds_emb = client._vision.predict_batch([blank, txt])
        assert preds_emb[1].embedding is not None and preds_emb[1].embedding.ndim == 1
        assert preds_emb[1].embedding.shape[0] >= 128
        assert 0.95 <= float(np.linalg.norm(preds_emb[1].embedding)) <= 1.05


def test_validate_all_batched_qirojudge_without_server() -> None:
    from qiroocr.config import AppConfig
    from qiroocr.models import ExtractedSub, Zone
    from qiroocr.validation.runner import validate_all

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "ep.mp4"
        _make_text_clip(vp, frames=25)
        cfg = AppConfig()
        cfg.validation["backend"] = "qirojudge"
        cfg.validation["cache_dir"] = str(Path(tmp) / "cache")
        cfg.validation["selective"] = False

        zone = Zone(id="z1", name="Dialogues", x=100, y=260, w=440, h=90)
        subs = [
            ExtractedSub(zone_id="z1", zone_name="Dialogues", style_name="Dialogues",
                         frame_start=10, frame_end=18, best_frame=14,
                         text="Sub 14", confidence=0.92),
            ExtractedSub(zone_id="z1", zone_name="Dialogues", style_name="Dialogues",
                         frame_start=1, frame_end=3, best_frame=2,
                         text="Flicker", confidence=0.55),
        ]
        validate_all(str(vp), [zone], {"z1": subs}, cfg)
        assert subs[0].validation_status in ("confirmed", "review")
        assert subs[1].deleted is True


def test_fast_mp4_timeline_parity() -> None:
    from qiroocr.extraction.timeline import _try_fast_mp4_timeline, load_timeline
    import av
    from fractions import Fraction

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "clip.mp4"
        _make_text_clip(vp, frames=35, fps=24.0)
        with av.open(str(vp)) as c:
            s = c.streams.video[0]
            fast = _try_fast_mp4_timeline(vp, c, s, Fraction(s.average_rate or s.guessed_rate))
        assert fast is not None
        full = load_timeline(str(vp))
        assert len(fast.times) == len(full.times) == 35
        assert fast.origin_pts == full.origin_pts
        assert max(abs(a - b) for a, b in zip(fast.times, full.times)) < 1e-9


def test_async_preview_and_frameview_pixmap_cache() -> None:
    from PySide6.QtWidgets import QApplication
    from qiroocr.frame_view import FrameView
    from qiroocr.playback import AsyncPreviewReader

    app = QApplication.instance() or QApplication(sys.argv)
    fv = FrameView()
    fv.resize(640, 360)
    img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
    fv.set_frame(img)
    fv.grab()
    first_pm = fv._scaled_pixmap
    assert first_pm is not None
    # Second repaint when moving zones must reuse the same scaled QPixmap.
    fv.grab()
    assert fv._scaled_pixmap is first_pm

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "prev.mp4"
        _make_text_clip(vp, frames=30)
        seen = []
        reader = AsyncPreviewReader(vp, on_frame=lambda idx, bgr, vw, vh, exact: seen.append(idx))
        try:
            reader.request(12, exact=True)
            for _ in range(80):
                hit = reader.get_cached(12, allow_draft=False)
                if hit is not None:
                    break
                app.processEvents()
                import time
                time.sleep(0.02)
            assert reader.get_cached(12, allow_draft=False) is not None
        finally:
            reader.close()


def test_lazy_settings_and_workspace_tab_switch_cache() -> None:
    from PySide6.QtWidgets import QApplication
    from qiroocr.config import AppConfig
    from qiroocr.main_window import MainWindow
    from qiroocr.settings_dialog import SettingsPage
    from qiroocr.workspace import Workspace
    from qiroocr.zone_panel import color_chip

    _app = QApplication.instance() or QApplication(sys.argv)
    assert color_chip("#f0b429", 12) is color_chip("#f0b429", 12)

    page = SettingsPage(AppConfig())
    assert 0 in page._built_tabs and 2 not in page._built_tabs
    page._ensure_tab(2)
    assert 2 in page._built_tabs and hasattr(page, "_val_quant")
    page.close()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg_p = Path(tmp) / "cfg.json"
        mw = MainWindow(config_path=cfg_p)
        mw._open_settings()
        p1 = mw._settings_page
        mw._close_settings()
        mw._open_settings()
        assert mw._settings_page is p1
        mw.close()

    ws = Workspace()
    t1 = ws._make_tab(None)
    t2 = ws._make_tab(None)
    ws.shared.setChecked(True)
    ws.tabs.setCurrentWidget(t1)
    ws._on_tab_changed(ws.tabs.indexOf(t1))
    with patch.object(t1, "_reload_presets", wraps=t1._reload_presets) as spy:
        ws._on_tab_changed(ws.tabs.indexOf(t1))
        assert spy.call_count == 0
    ws.close()


def test_logo_promo_and_low_sign_filtering() -> None:
    from qiroocr.models import ExtractedSub
    from qiroocr.validation.noise import reject_visual_non_dialogue
    from qiroocr.extraction.sign_scanner import filter_sign_tracks, _judge_sign_tracks_with_vision

    promo = ExtractedSub(zone_id="z1", zone_name="D", style_name="D",
                         frame_start=100, frame_end=115, best_frame=105,
                         text="扫描二维码关注官方微信公众号", confidence=0.98)
    assert reject_visual_non_dialogue(promo, [{"frame": 100, "kind": "dialogue", "has_text": 0.9}], {"reject_scene_noise": True})
    assert promo.deleted and promo.validation["rejection"]["reason"] == "logo_or_promo_banner"

    low_sign = ExtractedSub(zone_id="z1", zone_name="D", style_name="D",
                            frame_start=200, frame_end=203, best_frame=201,
                            text="玄铁宗", confidence=0.88)
    low_sign.validation["zone_outlier"] = {"y_off": 24.0, "h_ratio": 1.3, "reasons": ["y_offset"]}
    decs = [
        {"frame": 200, "has_text": 0.55, "reading_probability": 0.68, "kind": "sign", "kind_probability": 0.87, "text": "玄铁宗"},
        {"frame": 203, "has_text": 0.52, "reading_probability": 0.66, "kind": "sign", "kind_probability": 0.85, "text": "玄铁宗"},
    ]
    assert reject_visual_non_dialogue(low_sign, decs, {"reject_scene_noise": True})
    assert low_sign.deleted and low_sign.validation["rejection"]["reason"] == "outlier_flash_sign"

    promo_sign = ExtractedSub(zone_id="s1", zone_name="Names", style_name="Names",
                              frame_start=10, frame_end=100, best_frame=50,
                              text="独家热播中", confidence=0.95,
                              boxes=[[[1400, 50], [1850, 50], [1850, 100], [1400, 100]]])
    assert filter_sign_tracks([promo_sign], 1920, 1080, 25.0, 1000, "ch", {"filter_watermarks": True}) == []

    # Visual verification of corner watermark logo and overly low sign (dialogue leak vs real sign).
    class FakeCap:
        def set(self, *_a):
            return True
        def read_crop(self, x, y, w, h):
            return True, np.full((max(16, h), max(16, w), 3), 24, dtype=np.uint8)

    class FakePred:
        def __init__(self, kind, kp, ht):
            self.kind, self.kind_probability, self.has_text = kind, kp, ht

    class FakeJudge:
        available = True
        def predict_batch(self, crops):
            return [
                FakePred("empty", 0.90, 0.12),     # top-right corner logo
                FakePred("dialogue", 0.88, 0.92),  # dialogue text placed too low
                FakePred("sign", 0.86, 0.85),      # legitimate low sign
            ]

    s_logo = ExtractedSub(zone_id="s", zone_name="Names", style_name="Names", frame_start=10, frame_end=50, best_frame=20,
                          text="LOGO", confidence=0.95, boxes=[[[1700, 30], [1880, 30], [1880, 90], [1700, 90]]])
    s_low_dlg = ExtractedSub(zone_id="s", zone_name="Names", style_name="Names", frame_start=60, frame_end=80, best_frame=70,
                             text="我来了", confidence=0.95, boxes=[[[700, 760], [1100, 760], [1100, 810], [700, 810]]])
    s_low_real = ExtractedSub(zone_id="s", zone_name="Names", style_name="Names", frame_start=90, frame_end=140, best_frame=110,
                              text="天剑阁", confidence=0.95, boxes=[[[200, 750], [420, 750], [420, 800], [200, 800]]])
    with patch("qiroocr.validation.qiro_judge.get_shared_judge", return_value=FakeJudge()):
        kept = _judge_sign_tracks_with_vision(FakeCap(), [s_logo, s_low_dlg, s_low_real], 1920, 816, {"filter_watermarks": True})
    assert kept == [s_low_real]
    assert kept[0].validation["judge_sign_check"]["is_low"] is True


def test_box_nms_echo_dedup_and_static_edge_badges() -> None:
    from types import SimpleNamespace
    from qiroocr.extraction.paddle_runner import FastCpuOcr
    from qiroocr.extraction.pipeline import _dedup_line_echoes, _drop_static_edge_badges

    # 1. Overlapping trailing duplicate sub-box suppression in FastCpuOcr._lines
    eng = FastCpuOcr.__new__(FastCpuOcr)
    eng.PAD_X = 0.25
    eng.PAD_Y = 0.2
    eng.PAD_X_WIDE = 0.58
    main_poly = [[400, 30], [720, 30], [720, 74], [400, 74]]
    dup_poly = [[650, 34], [718, 34], [718, 56], [650, 56]]
    boxes = eng._lines([main_poly, dup_poly], 1250, 115)
    assert len(boxes) == 1

    def _mk_word(txt, x0, y0, x1, y1, conf=0.96):
        return SimpleNamespace(text=txt, confidence=conf, bounding_box=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    def _mk_frame(idx, lines):
        f = SimpleNamespace(start_index=idx, end_index=idx + 4, lines=lines, confidence=0.96, text="")
        f.text = "\n".join(" ".join(w.text for w in ln) for ln in lines)
        return f

    # 2. Overlapping right-word suffix echo dedup
    echo_frame = _mk_frame(10, [[
        _mk_word("封神榜真的出现了", 420, 30, 700, 72),
        _mk_word("见了", 660, 32, 708, 70),
    ]])
    cleaned_echo = _dedup_line_echoes([echo_frame])
    assert len(cleaned_echo[0].lines[0]) == 1
    assert cleaned_echo[0].lines[0][0].text == "封神榜真的出现了"

    # 3. Static corner badge stripper: removes edge badge '上集' without removing centered dialogue
    frames = []
    for k in range(25):
        fr_idx = k * 25
        # Centered dialogues over 25 seconds
        frames.append(_mk_frame(fr_idx, [[_mk_word(f"这是第{k}句真实对话内容", 430, 40, 820, 78)]]))
        # 5 intervals contaminated by static corner badge at x=1140..1210, plus 1 standalone badge frame
        if k in (2, 5, 8, 11, 14):
            frames[-1] = _mk_frame(fr_idx, [[
                _mk_word(f"这是第{k}句真实对话内容", 430, 40, 820, 78),
                _mk_word("上集", 1140, 12, 1210, 40),
            ]])
    frames.append(_mk_frame(999, [[_mk_word("上集", 1142, 14, 1212, 42)]]))

    stripped = _drop_static_edge_badges(frames, 25.0)
    assert all("上集" not in f.text for f in stripped)
    assert any("真实对话内容" in f.text for f in stripped)


def test_symbol_flash_rejection_and_short_gap_remerge() -> None:
    from qiroocr.models import ExtractedSub
    from qiroocr.validation.noise import reject_flash
    from qiroocr.extraction.stable_dialogues import verify_gap
    from qiroocr.models import Zone, StyleSpec
    from qiroocr.config import AppConfig

    for sym_txt, conf in [("-", 0.72), ("100", 0.88), ("*", 0.80)]:
        s = ExtractedSub(zone_id="z1", zone_name="D", style_name="D",
                         frame_start=50, frame_end=50, best_frame=50, text=sym_txt, confidence=conf)
        decs = [{"frame": 50, "has_text": 0.48, "kind": "empty", "kind_probability": 0.62}]
        assert reject_flash(s, decs, {"reject_flash": True})
        assert s.deleted

    real_cjk = ExtractedSub(zone_id="z1", zone_name="D", style_name="D",
                            frame_start=60, frame_end=61, best_frame=60, text="不要", confidence=0.95)
    decs_real = [
        {"frame": 60, "has_text": 0.86, "kind": "dialogue", "kind_probability": 0.90},
        {"frame": 61, "has_text": 0.84, "kind": "dialogue", "kind_probability": 0.89},
    ]
    assert not reject_flash(real_cjk, decs_real, {"reject_flash": True})
    assert not real_cjk.deleted

    # Short bright-flash gap merge vs dark empty gap no-merge in stable_dialogues.verify_gap
    class FlashCap:
        def __init__(self, flash_luma: float):
            self.frame = 0
            self.flash_luma = flash_luma
        def set(self, _prop, val):
            self.frame = int(val)
        def get(self, prop):
            return 1280 if prop == 3 else 120
        def read_crop(self, x, y, w, h):
            val = self.flash_luma if 11 <= self.frame <= 13 else 30.0
            return True, np.full((max(32, h), max(64, w), 3), int(val), dtype=np.uint8)

    class FakePool:
        def batch(self, _lang, crops):
            out = []
            for idx, c in enumerate(crops):
                if idx == 0 or idx == len(crops) - 1:
                    out.append([([[0, 0], [10, 0], [10, 10], [0, 10]], ("是诡异", 0.96))])
                else:
                    out.append([])
            return out

    cfg = AppConfig()
    zone = Zone(id="z1", name="D", x=0, y=0, w=1280, h=120, style=StyleSpec())
    left = ExtractedSub(zone_id="z1", zone_name="D", style_name="D", frame_start=5, frame_end=10, best_frame=8, text="是诡异", confidence=0.95)
    right = ExtractedSub(zone_id="z1", zone_name="D", style_name="D", frame_start=14, frame_end=22, best_frame=18, text="是诡异", confidence=0.95)

    res_flash = verify_gap(FlashCap(195.0), FakePool(), zone, left, right, [], cfg)
    assert res_flash["confirmed"] is True and res_flash["policy"] == "continuous-caption-v2"

    res_clean = verify_gap(FlashCap(30.0), FakePool(), zone, left, right, [], cfg)
    assert res_clean["confirmed"] is False


def test_qirojudge_fast_mode_decider_and_badge_strip() -> None:
    from qiroocr.config import AppConfig
    from qiroocr.extraction.fast_engine import _decider
    from qiroocr_fast.engines import QiroJudgeFastDecider
    from qiroocr_fast.pipeline import Decider, DECIDERS, _strip_recurring_edge_affix
    from qiroocr_fast.segment import Segment

    assert "qirojudge" in DECIDERS
    cfg = AppConfig()
    assert _decider(cfg) == "qirojudge"

    dec = QiroJudgeFastDecider()
    if dec._vision.available:
        assert dec.ping().startswith("QiroJudge-Vision-v")
        black = np.zeros((96, 384, 3), dtype=np.uint8)
        assert dec.has_text(black) < 0.25
        assert dec.same_text(black, black) >= 0.95
        with Decider("qirojudge", None, use_cache=True) as d:
            assert isinstance(d.client, QiroJudgeFastDecider)

    # _strip_recurring_edge_affix removes recurring corner token across >=4 partner dialogues over >=8s
    segs = []
    for k in range(6):
        txt = f"这是第{k}句主对话 上集" if k < 5 else "上集"
        segs.append(Segment(k * 50, k * 50 + 20, k * 2.0, k * 2.0 + 0.8, text=txt))
    cleaned = _strip_recurring_edge_affix(segs, 25.0)
    assert len(cleaned) == 5
    assert all("上集" not in s.text for s in cleaned)


def test_qirofast_v2_cpu_local_ocr_mask_and_wipe_merge() -> None:
    from PIL import Image, ImageDraw, ImageFont
    from qiroocr_fast.local_ocr import FastKeyframeOcr, clean_segment_boxes
    from qiroocr_fast.postmerge import absorb_fragments
    from qiroocr_fast.segment import Segment, small_mask, text_mask
    from qiroocr.config import AppConfig
    from qiroocr.extraction.fast_engine import _decider

    # 1. text_mask detects a single 1-character CJK subtitle >= 4 pixels on 1/4 small_mask
    img = Image.new("RGB", (480, 96), (25, 35, 50))
    draw = ImageDraw.Draw(img)
    fnt = None
    for cand in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(cand).is_file():
            try:
                fnt = ImageFont.truetype(cand, 44)
                break
            except OSError:
                pass
    if fnt is None:
        fnt = ImageFont.load_default()
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            if dx or dy:
                draw.text((215 + dx, 24 + dy), "这", font=fnt, fill=(8, 8, 12))
    draw.text((215, 24), "这", font=fnt, fill=(255, 255, 255))
    arr = np.array(img)[:, :, ::-1]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    assert int(small_mask(text_mask(gray)).sum()) >= 4

    # 2. FastKeyframeOcr runs strictly on CPUExecutionProvider (simulating VPS without GPU)
    f_ocr = FastKeyframeOcr(device="cpu")
    assert f_ocr.provider == "CPUExecutionProvider"

    # 3. clean_segment_boxes strips recurring static banner '上集回顾' & corner badge '上集'
    segs = []
    boxes_by_seg = []
    for k in range(6):
        s = Segment(k * 50, k * 50 + 25, k * 2.0, k * 2.0 + 1.0, best=k * 50 + 12,
                    crops={k * 50 + 12: arr})
        segs.append(s)
        boxes = [
            {"text": f"第{k}句主对话", "conf": 0.96, "x0": 450.0, "y0": 52.0, "x1": 750.0, "y1": 96.0, "cx": 600.0, "cy": 74.0, "w": 300.0, "h": 44.0},
            {"text": "上集回顾", "conf": 0.97, "x0": 480.0, "y0": 6.0, "x1": 620.0, "y1": 34.0, "cx": 550.0, "cy": 20.0, "w": 140.0, "h": 28.0},
            {"text": "上集", "conf": 0.95, "x0": 1120.0, "y0": 10.0, "x1": 1190.0, "y1": 38.0, "cx": 1155.0, "cy": 24.0, "w": 70.0, "h": 28.0},
        ]
        boxes_by_seg.append(boxes)
    clean_segment_boxes(segs, boxes_by_seg, 25.0)
    assert all("上集回顾" not in s.text and "上集" not in s.text for s in segs)
    assert all("主对话" in s.text for s in segs)

    # 4. absorb_fragments merges wipe-in prefix (<0.36s) but preserves real 0.8-1.2s lines ('古铜钟', '不要')
    rows = [
        {"start": 1.0, "end": 1.24, "text": "我忘却的"},
        {"start": 1.28, "end": 2.8, "text": "我忘却的重要之事"},
        {"start": 5.0, "end": 5.8, "text": "好"},
        {"start": 5.84, "end": 6.9, "text": "好哇"},
        {"start": 10.0, "end": 11.24, "text": "古铜钟"},
        {"start": 11.28, "end": 12.8, "text": "演化的古铜钟"},
        {"start": 15.0, "end": 15.88, "text": "不要"},
        {"start": 15.92, "end": 17.2, "text": "小妹妹不要"},
    ]
    merged = absorb_fragments(rows, gap=0.20, max_frag=0.28)
    assert len(merged) == 7
    assert merged[0]["text"] == "我忘却的重要之事"
    assert [r["text"] for r in merged[1:]] == ["好", "好哇", "古铜钟", "演化的古铜钟", "不要", "小妹妹不要"]

    # 5. FastKeyframeOcr deduplicates identical crops before OnnxDetection (1 det call for 2 identical crops)
    with patch.object(f_ocr.det, "predict", wraps=f_ocr.det.predict) as det_spy:
        f_ocr.read_crops_with_boxes([arr, arr.copy()])
        assert det_spy.call_count == 1
        assert len(det_spy.call_args[0][0]) == 1

    # 6. snap_exact_boundaries expands 25%-opacity fade-in and trims blank trailing frame
    from qiroocr_fast.pipeline import snap_exact_boundaries
    ref_crop = np.full((64, 200, 3), 20, dtype=np.uint8)
    ref_crop[16:48, 30:170] = 240
    blank_gray = np.full((64, 200), 20, dtype=np.uint8)
    fade25_gray = np.full((64, 200), 20, dtype=np.uint8)
    fade25_gray[16:48, 30:170] = 85   # ~29% contrast fade-in (< 188 bright threshold)
    full_gray = np.full((64, 200), 20, dtype=np.uint8)
    full_gray[16:48, 30:170] = 240
    luma_map = {
        3: blank_gray, 4: fade25_gray, 5: full_gray, 6: full_gray,
        7: full_gray, 8: full_gray, 9: blank_gray, 10: blank_gray,
    }
    times = np.arange(15, dtype=np.float64) * 0.04
    seg = Segment(start=5, end=9, t_start=float(times[5]), t_end=float(times[10]),
                  best=6, bbox=(24, 10, 176, 54), crops={6: ref_crop})
    snap_exact_boundaries([seg], "", (0, 0, 200, 64), times, 25.0, window=4, luma_map=luma_map)
    assert seg.start == 4 and seg.end == 8

    cfg = AppConfig()
    assert cfg.globals.get("fast_lens_mode") == "selective"
    assert _decider(cfg) == "qirojudge"


def test_qiro_judge_never_uses_directml_and_survives_ocr_pool_close() -> None:
    from qiroocr.extraction.paddle_runner import OcrPool
    from qiroocr.validation.qiro_judge import QiroJudgeVision, _pick_providers, get_shared_judge

    for dev in ("auto", "gpu", "dml", "cpu"):
        providers = _pick_providers(dev)
        assert providers == ["CPUExecutionProvider"], f"Unexpected provider for {dev!r}: {providers}"

    judge = QiroJudgeVision(device="gpu")
    judge._ensure_session()
    assert judge._session is not None
    assert "DmlExecutionProvider" not in judge._session.get_providers()

    shared = get_shared_judge(device="gpu")
    imgs = [np.zeros((100, 400, 3), dtype=np.uint8) for _ in range(8)]
    assert len(shared.predict_batch(imgs)) == 8

    crop = np.zeros((125, 1333, 3), dtype=np.uint8)
    cv2.putText(crop, "Test 123", (420, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    pool = OcrPool("auto")
    try:
        assert len(pool.batch("ch", [crop])) == 1
    finally:
        pool.close()

    after = shared.predict_batch(imgs)
    assert len(after) == 8


def test_fast_keyframe_ocr_survives_ocr_pool_close_shared_dml_session() -> None:
    from qiroocr.extraction.paddle_runner import OcrPool
    from qiroocr_fast.local_ocr import FastKeyframeOcr

    crop1 = np.zeros((125, 1333, 3), dtype=np.uint8)
    cv2.putText(crop1, "Line 1", (420, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    crop2 = np.zeros((125, 1333, 3), dtype=np.uint8)
    cv2.putText(crop2, "Line 2", (380, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (240, 240, 240), 3)
    crop3 = np.zeros((125, 1333, 3), dtype=np.uint8)
    cv2.putText(crop3, "Line 3", (460, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)

    fast = FastKeyframeOcr(device="auto")
    assert len(fast.read_crops_with_boxes([crop1])) == 1

    for c in (crop1, crop2):
        pool = OcrPool("auto")
        try:
            assert len(pool.batch("ch", [c])) == 1
        finally:
            pool.close()

    res2 = fast.read_crops_with_boxes([crop2])
    res3 = fast.read_crops_with_boxes([crop3])
    assert len(res2) == 1 and len(res3) == 1


def test_leading_overlap_box_merge_and_prefix_echo_dedup() -> None:
    from types import SimpleNamespace
    from qiroocr.extraction.paddle_runner import FastCpuOcr
    from qiroocr.extraction.pipeline import _dedup_line_echoes
    from qiroocr.validation.qiro_judge import JudgePrediction, _select_text
    from qiroocr_fast.local_ocr import _box_dict, _dedup_word_echoes, _suppress_overlap_polys

    eng = FastCpuOcr.__new__(FastCpuOcr)
    eng.PAD_X = 0.35
    eng.PAD_Y = 0.12
    eng.PAD_X_WIDE = 0.58

    # Simulated polygons: partial left char overlapping full line
    mm_polys = [
        [[434.6, 52.1], [479.0, 52.1], [479.0, 84.6], [434.6, 84.6]],
        [[466.6, 36.5], [892.8, 36.5], [892.8, 99.0], [466.6, 99.0]],
    ]
    wj_polys = [
        [[569.3, 32.6], [619.3, 32.6], [619.3, 70.3], [569.3, 70.3]],
        [[595.3, 23.1], [758.5, 23.1], [758.5, 83.7], [595.3, 83.7]],
    ]
    assert len(eng._lines(mm_polys, 1333, 125)) == 1
    assert len(eng._lines(wj_polys, 1333, 125)) == 1
    assert len(_suppress_overlap_polys(mm_polys, 1333, 125)) == 1
    assert len(_suppress_overlap_polys(wj_polys, 1333, 125)) == 1

    # Non-overlapping side-by-side end-credit columns must stay separate
    cols = [
        [[449.0, 14.0], [591.0, 14.0], [591.0, 62.0], [449.0, 62.0]],
        [[722.0, 11.0], [866.0, 11.0], [866.0, 65.0], [722.0, 65.0]],
    ]
    assert len(eng._lines(cols, 1333, 125)) == 2
    assert len(_suppress_overlap_polys(cols, 1333, 125)) == 2

    def _mk_word(txt, x0, y0, x1, y1, conf=0.96):
        return SimpleNamespace(text=txt, confidence=conf, bounding_box=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    def _mk_frame(idx, lines):
        f = SimpleNamespace(start_index=idx, end_index=idx + 4, lines=lines, confidence=0.96, text="")
        f.text = "\n".join(" ".join(w.text for w in ln) for ln in lines)
        return f

    cleaned_mm = _dedup_line_echoes([
        _mk_frame(7423, [[_mk_word("只", 423, 48, 498, 89), _mk_word("只要能进入圣药园", 428, 28, 916, 106)]])
    ])
    assert [w.text for w in cleaned_mm[0].lines[0]] == ["只要能进入圣药园"]

    cleaned_wj = _dedup_line_echoes([
        _mk_frame(9934, [[_mk_word("一佥", 554, 28, 641, 75), _mk_word("一剑葬天", 558, 15, 780, 91)]])
    ])
    assert [w.text for w in cleaned_wj[0].lines[0]] == ["一剑葬天"]

    # Real repeated words WITHOUT horizontal overlap must not be removed
    non_overlap = _dedup_line_echoes([
        _mk_frame(100, [[_mk_word("快", 400, 30, 440, 80), _mk_word("快走", 500, 30, 600, 80)]])
    ])
    assert [w.text for w in non_overlap[0].lines[0]] == ["快", "快走"]

    local_wj = _dedup_word_echoes([
        _box_dict("一佥", 0.91, 554, 28, 641, 75),
        _box_dict("一剑葬天", 0.99, 558, 15, 780, 91),
    ])
    assert [w["text"] for w in local_wj] == ["一剑葬天"]

    local_non_overlap = _dedup_word_echoes([
        _box_dict("快", 0.96, 400, 30, 440, 80),
        _box_dict("快走", 0.96, 500, 30, 600, 80),
    ])
    assert [w["text"] for w in local_non_overlap] == ["快", "快走"]

    pred = JudgePrediction(
        has_text=0.98,
        kind="dialogue",
        kind_probability=0.95,
        kind_probs=(0.95, 0.03, 0.02),
        lang="chinese",
        lang_probability=0.99,
        lang_probs={"chinese": 0.99, "english": 0.005, "mixed": 0.003, "empty": 0.002},
    )
    selected, prob = _select_text(["一佥 一剑葬天", "一剑葬天"], pred, "一剑葬天", 0.99, 0.5)
    assert selected == "一剑葬天" and prob >= 0.98


def test_v4_playback_cursor_xeon_scaling_and_version() -> None:
    import time
    from qiroocr import __version__
    from qiroocr.extraction.hardware import resolve_perf_profile
    from qiroocr.playback import AsyncPreviewReader
    from qiroocr_fast.local_ocr import FastKeyframeOcr

    assert __version__ == "4.1.0"

    hw_xeon = {
        "physical_cores": 32, "logical_cores": 64, "ram_mb": 65536,
        "cuda_name": "", "cuda_vram_mb": 0,
        "adapters": [], "has_dml": False, "has_discrete_gpu": False,
    }
    xeon_auto = resolve_perf_profile({"perf_profile": "auto", "device": "cpu"}, hw_xeon)
    xeon_max = resolve_perf_profile({"perf_profile": "max", "device": "cpu"}, hw_xeon)
    assert xeon_auto["ocr_chunks"] >= 6 and xeon_auto["cpu_intra_threads"] <= 8
    assert xeon_max["ocr_chunks"] >= 6 and xeon_max["det_batch_size"] >= 2

    with patch("qiroocr.extraction.hardware.detect_hardware", return_value=hw_xeon):
        fast_xeon = FastKeyframeOcr(device="cpu", box_thresh=0.41)
        assert fast_xeon._cpu_workers > 1
        assert len(fast_xeon._worker_pool) == fast_xeon._cpu_workers

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "play_seq.mp4"
        _make_text_clip(vp, frames=35)
        emitted: list[int] = []
        reader = AsyncPreviewReader(
            vp,
            on_frame=lambda idx, bgr, vw, vh, exact: emitted.append(idx),
            max_size=(1920, 1080),
            cache_frames=96,
            prefetch_frames=24,
        )
        try:
            for _ in range(100):
                if reader._opened:
                    break
                time.sleep(0.01)
            reader.set_playing(True, 0)
            for _ in range(100):
                if reader.get_cached(10, allow_draft=False) is not None:
                    break
                time.sleep(0.01)
            reader.update_play_cursor(10)
            assert reader._pending_seek is None
            assert reader.get_cached(10, allow_draft=False) is not None
        finally:
            reader.close()


def test_load_timeline_concurrent_writes_no_winerror32() -> None:
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from qiroocr.extraction import timeline as tl_mod

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        vp = Path(tmp) / "concurrent.mp4"
        _make_text_clip(vp, frames=25)
        st = vp.stat()
        identity = f"pts-v3:{vp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        cache_dir = Path(tl_mod.__file__).resolve().parents[3] / ".cache" / "timestamps"
        target = cache_dir / (hashlib.sha256(identity.encode()).hexdigest() + ".json")

        with tl_mod._TIMELINE_LOCK:
            tl_mod._TIMELINE_MEM.pop(identity, None)
        target.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            tls = list(pool.map(lambda _i: tl_mod.load_timeline(vp), range(8)))
        assert len(tls) == 8
        assert all(len(t.times) == 25 for t in tls)

        sample = tls[0]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _i: tl_mod._write_timeline_cache(target, sample), range(8)))
        assert target.exists()


def test_dml_bucketing_and_gpu_adapter_detection():
    import numpy as np
    from unittest.mock import patch
    from qiroocr.extraction import hardware as hw_mod, onnx_ocr, paddle_runner

    assert onnx_ocr._dml_batch_bucket(1) == 1
    assert onnx_ocr._dml_batch_bucket(3) == 4
    assert onnx_ocr._dml_batch_bucket(6) == 8
    assert onnx_ocr._dml_batch_bucket(13) == 16
    assert onnx_ocr._dml_batch_bucket(21) == 32
    assert onnx_ocr._dml_rec_width(328) == 480
    assert onnx_ocr._dml_rec_width(120) == 320
    assert onnx_ocr._dml_rec_width(640) == 640

    seen_shapes = []

    class _FakeRecSession:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            seen_shapes.append(x.shape)
            # Return one simulated logit row per input tensor row.
            return [np.zeros((x.shape[0], 10, 4), dtype=np.float32)]

    rec = onnx_ocr.OnnxRecognition.__new__(onnx_ocr.OnnxRecognition)
    rec.provider = "DmlExecutionProvider"
    rec.session = _FakeRecSession()
    rec._run_lock = __import__("threading").Lock()
    rec.input = "x"
    rec.chars = ["blank", "a", "b", " "]
    rec.batch_size = 32
    crops = [np.zeros((48, 328, 3), np.uint8), np.zeros((48, 336, 3), np.uint8)]
    out_dml = rec.predict(crops)
    assert len(out_dml) == 2
    assert seen_shapes[-1] == (4, 3, 48, 480), seen_shapes[-1]

    rec.provider = "CPUExecutionProvider"
    out_cpu = rec.predict(crops)
    assert len(out_cpu) == 2
    assert seen_shapes[-1] == (2, 3, 48, 336), seen_shapes[-1]

    for adapter in ("Intel(R) Arc(TM) 140V GPU (8GB)", "Radeon Instinct MI6"):
        hw_mod._HW_CACHE = None
        with patch.object(hw_mod, "_cuda_gpu_info", return_value=("", 0)), \
                patch.object(hw_mod, "_display_adapters", return_value=[adapter]):
            info = hw_mod.detect_hardware()
        assert info["has_discrete_gpu"] is True, (adapter, info)

    hw_mod._HW_CACHE = None

    class _FakePaddleEngine:
        backend = "paddle"
        device_id = 0

    pool = paddle_runner.OcrPool.__new__(paddle_runner.OcrPool)
    pool.mode = "gpu"
    pool.det_model_name = "PP-OCRv5_mobile_det"
    pool.reuse_kernels = False
    pool.onnx_device = "auto"
    pool.intra_threads = None
    pool.status = None
    pool._local_lock = __import__("threading").Lock()
    pool._local_engines = {}
    pool._last_perf = {}
    with patch.object(paddle_runner, "FastCpuOcr", return_value=_FakePaddleEngine()):
        pool._ensure_local("ch")
    assert pool.status["backend"] == "paddle"
    assert pool.status["device"] == "gpu"
    assert "PaddleOCR" in pool.status["name"]
    assert "DirectML" not in pool.status["name"]


def test_dml_oom_unicode_decode_recovery_and_shared_ram_profile():
    import numpy as np
    from qiroocr import workers
    from qiroocr.extraction import hardware as hw_mod, onnx_ocr

    raw_err = b"8007000E No est\xe1 disponible m\xe1s memoria para completar esta operaci\xf3n."
    u_err = UnicodeDecodeError("utf-8", raw_err, 12, 13, "invalid continuation byte")
    formatted = onnx_ocr._format_ort_error(u_err)
    assert "operación" in formatted and "está" in formatted, formatted
    assert "operación" in workers._format_worker_error(u_err)

    # 1) OnnxRecognition: wide crop batch cap (<=4) + fallback a bs=1 + fallback a CPU
    dml_calls = []

    class _CapRecSession:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            dml_calls.append(x.shape)
            return [np.zeros((x.shape[0], 12, 4), dtype=np.float32)]

    rec = onnx_ocr.OnnxRecognition.__new__(onnx_ocr.OnnxRecognition)
    rec.provider = "DmlExecutionProvider"
    rec.session = _CapRecSession()
    rec._run_lock = __import__("threading").Lock()
    rec._cpu_init_lock = __import__("threading").Lock()
    rec._cpu_session = None
    rec._cpu_lock = None
    rec._cpu_input = None
    rec.input = "x"
    rec.chars = ["blank", "a", "b", " "]
    rec.batch_size = 16
    wide_crops = [np.zeros((48, 2200, 3), np.uint8) for _ in range(10)]
    out_wide = rec.predict(wide_crops)
    assert len(out_wide) == 10
    assert all(shape[0] <= 4 and shape[3] == 2240 for shape in dml_calls), dml_calls

    # Si un lote > 1 lanza UnicodeDecodeError, reintenta bs=1 en GPU antes de pasar a CPU.
    class _RetrySingleRecSession:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            if x.shape[0] > 1:
                raise u_err
            return [np.zeros((x.shape[0], 10, 4), dtype=np.float32)]

    rec.session = _RetrySingleRecSession()
    assert len(rec.predict([np.zeros((48, 320, 3), np.uint8) for _ in range(3)])) == 3

    # If even bs=1 OOMs on DirectML, fall back transparently to the CPU session.
    cpu_calls = []

    class _AlwaysOomDmlSession:
        def run(self, _out, _feed):
            raise u_err

    class _CpuRecSession:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            cpu_calls.append(x.shape)
            return [np.zeros((x.shape[0], 10, 4), dtype=np.float32)]

    rec.session = _AlwaysOomDmlSession()
    rec._cpu_session = _CpuRecSession()
    rec._cpu_lock = __import__("threading").Lock()
    rec._cpu_input = "x"
    assert len(rec.predict([np.zeros((48, 320, 3), np.uint8) for _ in range(3)])) == 3
    assert len(cpu_calls) == 3

    # 2) OnnxDetection: canvas rounded to multiples of 64 and transparent CPU fallback.
    det_dml_shapes = []
    det_cpu_shapes = []

    class _FailDetDml:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            det_dml_shapes.append(x.shape)
            raise u_err

    class _CpuDetSession:
        def run(self, _out, feed):
            x = next(iter(feed.values()))
            det_cpu_shapes.append(x.shape)
            return [np.zeros((x.shape[0], 1, x.shape[2], x.shape[3]), dtype=np.float32)]

    det = onnx_ocr.OnnxDetection.__new__(onnx_ocr.OnnxDetection)
    det.provider = "DmlExecutionProvider"
    det.limit_side = 960
    det.thresh = 0.3
    det.box_thresh = 0.6
    det.unclip = 1.5
    det.batch_size = 8
    det.session = _FailDetDml()
    det._run_lock = __import__("threading").Lock()
    det._cpu_init_lock = __import__("threading").Lock()
    det._cpu_session = _CpuDetSession()
    det._cpu_lock = __import__("threading").Lock()
    det._cpu_input = "x"
    det.input = "x"
    # Images 96x180 and 96x200 share the same multiple-of-64 canvas (128, 192).
    det_out = det.predict([np.zeros((96, 180, 3), np.uint8), np.zeros((96, 200, 3), np.uint8)])
    assert len(det_out) == 2
    assert det_dml_shapes[0] == (4, 3, 128, 192), det_dml_shapes
    assert all(s == (1, 3, 128, 192) for s in det_cpu_shapes), det_cpu_shapes

    # 3) DirectML performance profile on laptop with 16 GB shared RAM.
    hw_16g_arc = {
        "physical_cores": 8,
        "logical_cores": 8,
        "ram_mb": 16384,
        "cuda_vram_mb": 0,
        "has_dml": True,
        "has_discrete_gpu": True,
    }
    prof = hw_mod.resolve_perf_profile({"perf_profile": "auto"}, hw_16g_arc)
    assert prof["ocr_chunks"] == 2
    assert prof["det_batch_size"] == 8
    assert prof["rec_batch_size"] == 16


if __name__ == "__main__":
    test_qiro_judge_vision_model_and_probe()
    test_validate_all_batched_qirojudge_without_server()
    test_fast_mp4_timeline_parity()
    test_async_preview_and_frameview_pixmap_cache()
    test_lazy_settings_and_workspace_tab_switch_cache()
    test_logo_promo_and_low_sign_filtering()
    test_box_nms_echo_dedup_and_static_edge_badges()
    test_symbol_flash_rejection_and_short_gap_remerge()
    test_qirojudge_fast_mode_decider_and_badge_strip()
    test_qirofast_v2_cpu_local_ocr_mask_and_wipe_merge()
    test_qiro_judge_never_uses_directml_and_survives_ocr_pool_close()
    test_fast_keyframe_ocr_survives_ocr_pool_close_shared_dml_session()
    test_leading_overlap_box_merge_and_prefix_echo_dedup()
    test_v4_playback_cursor_xeon_scaling_and_version()
    test_load_timeline_concurrent_writes_no_winerror32()
    test_dml_bucketing_and_gpu_adapter_detection()
    test_dml_oom_unicode_decode_recovery_and_shared_ram_profile()
    print("TODO OK")
