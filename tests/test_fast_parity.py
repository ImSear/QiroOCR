from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qiroocr.extraction.fast_engine import _frame_of, _to_subs, ocr_language
from qiroocr.extraction.timeline import Timeline
from qiroocr.models import StyleSpec, Zone
from qiroocr_fast import local_ocr, pipeline, segment


def test_timeline_fps_and_no_skip_preserves_short_gap(tmp_path: Path) -> None:
    vid = tmp_path / "gap.mp4"
    w, h, fps, n_frames = 320, 80, 25.0, 60
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # Two identical lines [10..18] and [22..30] separated by a 3-frame blank gap [19..21].
    for i in range(n_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        if 10 <= i <= 18 or 22 <= i <= 30:
            cv2.putText(frame, "HELLO", (80, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
            cv2.putText(frame, "HELLO", (80, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    segs, out_fps, n_out, act, times, _masks = segment.scan(str(vid), (0, 0, w, h))
    assert abs(out_fps - 25.0) < 0.1
    assert n_out == n_frames
    assert len(segs) == 2
    assert (segs[0].start, segs[0].end) == (10, 18)
    assert (segs[1].start, segs[1].end) == (22, 30)
    assert int(act[19:22].max()) < 6


def test_colored_low_contrast_text_mask() -> None:
    gray = np.full((60, 200), 120, dtype=np.uint8)
    cv2.putText(gray, "TEST", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 95, 5)
    cv2.putText(gray, "TEST", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 168, 2)
    m = segment.text_mask(gray)
    assert int(m.sum()) >= 40


def test_local_ocr_filtering_and_spanish_support() -> None:
    words = [
        {"text": "NESCAFE", "conf": 0.95, "x0": 40.0, "y0": 20.0, "x1": 160.0, "y1": 80.0, "cx": 100.0, "cy": 50.0, "w": 120.0, "h": 60.0},
        {"text": "你好", "conf": 0.98, "x0": 400.0, "y0": 20.0, "x1": 520.0, "y1": 84.0, "cx": 460.0, "cy": 52.0, "w": 120.0, "h": 64.0},
        {"text": "噪声", "conf": 0.42, "x0": 540.0, "y0": 20.0, "x1": 620.0, "y1": 84.0, "cx": 580.0, "cy": 52.0, "w": 80.0, "h": 64.0},
    ]
    txt, conf, _meta, _bbox = local_ocr.join_boxes_to_text(words, shape=(117, 1250, 3), lang="ch", conf_thresh=0.72)
    assert txt == "你好"
    assert conf >= 0.95

    es_words = [
        {"text": "¿Cómo", "conf": 0.92, "x0": 200.0, "y0": 20.0, "x1": 350.0, "y1": 80.0, "cx": 275.0, "cy": 50.0, "w": 150.0, "h": 60.0},
        {"text": "estás?", "conf": 0.94, "x0": 370.0, "y0": 20.0, "x1": 510.0, "y1": 80.0, "cx": 440.0, "cy": 50.0, "w": 140.0, "h": 60.0},
    ]
    es_txt, _es_conf, _es_meta, _es_bbox = local_ocr.join_boxes_to_text(es_words, shape=(117, 1250, 3), lang="es", conf_thresh=0.72)
    assert es_txt == "¿Cómo estás?"
    assert pipeline._has_valid_text(es_txt, require_cjk=False) is True

    ov_model = {"badges": [], "axis_x": 625.0, "med_y": 50.0, "med_h": 64.0, "tol_xy": 96.0, "centered_zone": True}
    filtered = local_ocr.filter_frame_boxes(
        [
            {"text": "守门", "conf": 0.99, "x0": 540.0, "y0": 18.0, "x1": 700.0, "y1": 86.0, "cx": 620.0, "cy": 52.0, "w": 160.0, "h": 68.0},
            {"text": "加啡", "conf": 0.96, "x0": 692.0, "y0": 87.0, "x1": 723.0, "y1": 107.0, "cx": 707.5, "cy": 97.0, "w": 31.0, "h": 20.0},
            {"text": "宝接", "conf": 0.96, "x0": 60.0, "y0": 0.0, "x1": 400.0, "y1": 117.0, "cx": 230.0, "cy": 58.5, "w": 340.0, "h": 117.0},
        ],
        ov_model,
    )
    assert [w["text"] for w in filtered] == ["守门"]


def test_bnd_text_match_folding_and_effective_lang() -> None:
    ok, _soft = pipeline._bnd_text_match("薑副司", 0.91, "姜副司")
    assert ok is True
    ok_short, soft_short = pipeline._bnd_text_match("金鸟", 0.79, "金乌")
    assert not ok_short and soft_short is True

    opt_es = pipeline.Options(video="x.mp4", lens_lang="es", ocr_lang="es", require_cjk=True)
    lang, req_cjk = pipeline._effective_lang_and_cjk(opt_es)
    assert lang == "es" and req_cjk is False


def test_fast_engine_timeline_frame_mapping() -> None:
    times = [i * 0.04 for i in range(100)]
    tl = Timeline(times=times, final=4.0, fps_num=25, fps_den=1, variable=False, origin_pts=0)
    info = SimpleNamespace(fps=25.0, timeline=tl)
    zone = Zone(name="Dialogues", x=0, y=0, w=1280, h=720, style=StyleSpec(name="Dialogues"))
    cfg = SimpleNamespace(globals={"lang": "es"})
    assert ocr_language(zone, cfg) == "es"

    rows = [
        {"t_start": times[10], "t_end": times[25], "text": "Hola", "notes": []},
        {"t_start": times[95], "t_end": tl.final, "text": "Fin", "notes": []},
    ]
    subs = _to_subs(rows, zone, info)
    assert len(subs) == 2
    assert (subs[0].frame_start, subs[0].frame_end) == (10, 24)
    assert (subs[1].frame_start, subs[1].frame_end) == (95, 99)
    assert _frame_of(times[10], info) == 10


def test_filter_frame_boxes_drops_isolated_off_axis_scene_char() -> None:
    ov_model = {
        "badges": [],
        "axis_x": 625.0,
        "med_h": 64.0,
        "med_y": 54.0,
        "tol_xy": 36.0,
        "centered_zone": True,
    }
    words = [
        {"text": "我女儿", "x0": 545, "x1": 710, "cx": 627.5, "cy": 54.0, "h": 71},
        {"text": "味", "x0": 710, "x1": 857, "cx": 783.5, "cy": 54.0, "h": 96},
        {"text": "山", "x0": 119, "x1": 233, "cx": 176.0, "cy": 54.0, "h": 64},
    ]
    assert [w["text"] for w in local_ocr.filter_frame_boxes(words, ov_model)] == ["我女儿"]

    # Wide multi-box dialogue keeps a valid final 1-char box aligned on the baseline.
    wide_words = [
        {"text": "还请前辈点拨一", "x0": 370, "x1": 820, "cx": 595.0, "cy": 54.0, "h": 64},
        {"text": "二", "x0": 825, "x1": 885, "cx": 855.0, "cy": 54.0, "h": 64},
    ]
    assert [w["text"] for w in local_ocr.filter_frame_boxes(wide_words, ov_model)] == [
        "还请前辈点拨一",
        "二",
    ]

    # Contiguous multi-word centered Latin dialogue stays intact.
    latin_words = [
        {"text": "Hola", "x0": 540, "x1": 620, "cx": 580.0, "cy": 54.0, "h": 62},
        {"text": "mundo", "x0": 635, "x1": 740, "cx": 687.5, "cy": 54.0, "h": 62},
    ]
    assert [w["text"] for w in local_ocr.filter_frame_boxes(latin_words, ov_model)] == ["Hola", "mundo"]


def test_qirojudge_empty_noise_gate() -> None:
    assert pipeline._is_qirojudge_empty_noise(SimpleNamespace(kind="empty", has_text=0.02), "山", 0.99, 5)
    assert pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="sign", has_text=0.82, kind_probability=0.95, kind_probs=(0.003, 0.95, 0.047)),
        "山",
        0.99,
        4,
        full_has_text=0.025,
    )
    # Real 1-char dialogue where full-frame QiroJudge saw dialogue (0.96) and dur > 5 must be kept.
    assert not pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="sign", has_text=0.98, kind_probability=0.975, kind_probs=(0.018, 0.975, 0.007)),
        "啊",
        1.0,
        15,
        full_has_text=0.958,
    )
    assert pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="empty", has_text=0.31, kind_probs=(0.055, 0.254, 0.691)),
        "上",
        0.999,
        25,
        full_has_text=0.033,
    )
    assert pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="sign", has_text=0.98, kind_probability=0.981, kind_probs=(0.01, 0.981, 0.009)),
        "下",
        0.95,
        25,
        full_has_text=0.018,
    )
    assert not pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="empty", has_text=0.211, kind_probs=(0.066, 0.089, 0.845)),
        "有些事",
        1.0,
        24,
        full_has_text=0.983,
    )
    assert pipeline._is_qirojudge_empty_noise(
        SimpleNamespace(kind="dialogue", has_text=0.90),
        "你",
        0.996,
        13,
        full_has_text=0.019,
    )
    assert not pipeline._is_qirojudge_empty_noise(SimpleNamespace(kind="dialogue", has_text=0.92), "我", 0.95, 5)
    assert not pipeline._is_qirojudge_empty_noise(SimpleNamespace(kind="empty", has_text=0.22), "很久以前的事情", 0.97, 25)


def test_spanish_consensus_key_and_valid_text() -> None:
    assert pipeline._cons_key("Pero...", False) != pipeline._cons_key("Pero..", False)
    assert pipeline._cons_key("¿Estás bien?", False) != pipeline._cons_key("¿Estás bien?.", False)
    assert pipeline._cons_key("muerte", False) != pipeline._cons_key("muérte", False)
    assert pipeline._cons_key("薑副司", True) == pipeline._cons_key("姜副司", True)
    assert pipeline._has_valid_text("Si está vivo", False)
    assert not pipeline._has_valid_text("Si está vivo", True)


def test_scan_end_crop_and_roi_cache_zero_reopen(tmp_path: Path, monkeypatch) -> None:
    from qiroocr.extraction.timeline import RoiCache

    vid = tmp_path / "roicache.mp4"
    w, h, fps, n_frames = 320, 80, 25.0, 40
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        if 8 <= i <= 21:
            cv2.putText(frame, "TEST", (80, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
            cv2.putText(frame, "TEST", (80, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    segs, _fps, _n, _act, times, _masks = segment.scan(str(vid), (0, 0, w, h), min_frames=2)
    assert len(segs) == 1
    assert segs[0].end in segs[0].crops

    rc = RoiCache(max_bytes=64 * 1024 * 1024)
    zkey = "0:0:320:80"
    with segment.IndexedFrameGrabber(str(vid), (0, 0, w, h), times, roi_cache=rc, zone_key=zkey) as g:
        got = g.get_many([10], preload_indices={9, 10, 11, 12})
        assert 10 in got
    assert rc.get(zkey, 11) is not None and rc.get(zkey, 12) is not None

    # Pre-cached queries via RoiCache must not open PyAV at all.
    import av
    monkeypatch.setattr(av, "open", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected av.open")))
    res = segment.grab_frame_indices(str(vid), (0, 0, w, h), times, [11, 12], roi_cache=rc, zone_key=zkey)
    assert set(res) == {11, 12}


def test_choose_provider_prefers_cuda_then_dml_then_cpu(monkeypatch) -> None:
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert local_ocr._choose_provider("gpu") == "CUDAExecutionProvider"
    assert local_ocr._choose_provider("auto") == "CUDAExecutionProvider"
    assert local_ocr._choose_provider("cpu") == "CPUExecutionProvider"

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert local_ocr._choose_provider("gpu") == "DmlExecutionProvider"
    assert local_ocr._choose_provider("dml") == "DmlExecutionProvider"

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert local_ocr._choose_provider("gpu") == "CPUExecutionProvider"


def test_bisected_best_bypasses_stale_parent_empty_noise() -> None:
    tp = SimpleNamespace(has_text=0.02, kind="dialogue", is_watermark=0.05, is_fade=0.0)
    # Unsplit confirmed text (dur <= 15) with stale low has_text gets flagged when full_has_text is passed.
    assert pipeline._is_qirojudge_empty_noise(tp, "请", 0.99, 8, full_has_text=0.02) is True
    # After _bisected_best / local_split clears full_has_text to None, a high-conf short char is kept.
    seg = segment.Segment(start=48, end=56, t_start=1.92, t_end=2.24, best=48)
    setattr(seg, "_bisected_best", True)
    full_ht = None if getattr(seg, "_bisected_best", False) or "local_split" in seg.notes else 0.02
    assert pipeline._is_qirojudge_empty_noise(tp, "请", 0.99, 8, full_has_text=full_ht) is False


def test_cpu_rec_batch_width_sorting_preserves_order() -> None:
    seen_widths: list[int] = []

    class _FakeRec:
        def predict(self, batch):
            seen_widths.extend(img.shape[1] for img in batch)
            return [(f"w{img.shape[1]}", 0.95) for img in batch]

    ocr = local_ocr.FastKeyframeOcr.__new__(local_ocr.FastKeyframeOcr)
    ocr.provider = "CPUExecutionProvider"
    ocr.det = None
    ocr.rec = _FakeRec()
    ocr.rec_batch = 16
    ocr._rec_batch = 16

    imgs = [
        np.zeros((48, 300, 3), dtype=np.uint8),
        np.zeros((48, 80, 3), dtype=np.uint8),
        np.zeros((48, 180, 3), dtype=np.uint8),
    ]
    out = ocr._run_rec_batch(imgs)
    assert seen_widths == [80, 180, 300]
    assert out == [("w300", 0.95), ("w80", 0.95), ("w180", 0.95)]


def test_bench_instabox_vps_no_hardcoded_secrets() -> None:
    for name in ("bench_instabox_vps.py", "bench_instabox_5eps.py"):
        script = ROOT / "scripts" / name
        if script.exists():
            text = script.read_text(encoding="utf-8")
            assert "INSTABOX_API_KEY" in text
            assert ("ib" + "k_") not in text
            assert ("ib" + "a_") not in text


def test_resolve_span_best_crops_avoids_missing_midpoint_keyerror() -> None:
    img_a = np.zeros((40, 120, 3), dtype=np.uint8)
    img_b = np.ones((40, 120, 3), dtype=np.uint8)
    # Merged span [29220..29246] has midpoint 29233 not in decoded anchor crops.
    pool = {29224: img_a, 29242: img_b}
    best_f, keep_c = pipeline._resolve_span_best_crops(29220, 29246, pool, {})
    assert best_f in keep_c
    assert best_f in (29224, 29242)

    seg = segment.Segment(start=29220, end=29246, t_start=0.0, t_end=1.0, best=29233, crops={29224: img_a})
    out = pipeline._seg_best_crop(seg)
    assert out is img_a
    assert seg.best == 29224


