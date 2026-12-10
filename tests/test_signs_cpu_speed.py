"""Unit and integration tests for CPU/VPS optimizations in local sign detection."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.extraction.sign_gate import (
    GATE_H,
    GATE_W,
    THUMB_H,
    THUMB_W,
    SignGatekeeper,
    _fast_luma_thumb_av,
    _frame_to_gate_rgb,
    _scale_dlg_rects,
    _thumb_is_static,
    gate_available,
    uncovered_heatmap_rois,
)
from qiroocr.extraction.sign_scanner import (
    _SignRoiCache,
    _mask_dialogue_in_crop,
    _roi_lock_matches,
    _roi_lock_signature,
    scan_signs_fast,
)


def _make_yuv_av_frame(bgr: np.ndarray):
    frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
    return frame.reformat(format="yuv420p")


def test_fast_luma_thumb_and_static_skip_respects_dialogue_and_small_signs():
    bg = np.full((540, 960, 3), 30, dtype=np.uint8)
    f0 = _make_yuv_av_frame(bg)

    # Dialogue changes inside excluded bottom strip must be ignored by static check.
    bg_dlg = bg.copy()
    cv2.putText(bg_dlg, "DIALOGUE", (320, 495), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    f1 = _make_yuv_av_frame(bg_dlg)

    # A small sign appearing outside dialogue must NOT be treated as static.
    bg_sign = bg_dlg.copy()
    cv2.rectangle(bg_sign, (80, 60), (240, 140), (245, 245, 245), -1)
    f2 = _make_yuv_av_frame(bg_sign)

    dlg_sm = _scale_dlg_rects([(250, 440, 720, 520)], 960, 540)
    t0 = _fast_luma_thumb_av(f0, dlg_sm)
    t1 = _fast_luma_thumb_av(f1, dlg_sm)
    t2 = _fast_luma_thumb_av(f2, dlg_sm)

    assert t0 is not None and t0.shape == (THUMB_H, THUMB_W)
    assert _thumb_is_static(t0, t1) is True
    assert _thumb_is_static(t1, t2) is False


def test_fast_gate_rgb_matches_swscale_reformat():
    bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    bgr[:, :640] = (40, 120, 200)
    bgr[:, 640:] = (210, 80, 50)
    cv2.rectangle(bgr, (200, 150), (500, 300), (255, 255, 255), -1)
    av_f = _make_yuv_av_frame(bgr)

    ref = av_f.reformat(width=GATE_W, height=GATE_H, format="rgb24").to_ndarray()
    fast = _frame_to_gate_rgb(av_f)
    assert fast.shape == (GATE_H, GATE_W, 3) and fast.dtype == np.uint8
    assert float(np.abs(ref.astype(np.int16) - fast.astype(np.int16)).mean()) < 4.5


def test_uncovered_heatmap_rois_masks_locked_and_keeps_new_sign():
    hm = np.zeros((12, 20), dtype=np.float32)
    hm[1:4, 1:4] = 0.90  # locked corner sign
    hm[2:5, 14:17] = 0.85  # new sign on right side

    covered_only = uncovered_heatmap_rois(hm, [(96.0, 72.0, 384.0, 360.0)], 1920, 1080, [], thresh=0.35)
    assert len(covered_only) == 1
    rx0, _ry0, rx1, _ry1 = covered_only[0]
    assert rx0 > 1000 and rx1 <= 1920

    both_covered = uncovered_heatmap_rois(
        hm,
        [(96.0, 72.0, 384.0, 360.0), (1344.0, 180.0, 1632.0, 450.0)],
        1920,
        1080,
        [],
        thresh=0.35,
    )
    assert both_covered == []


def test_sign_roi_cache_subcrop_and_eviction():
    cache = _SignRoiCache(max_bytes=8 * 1024 * 1024)
    big = np.full((600, 800, 3), 77, dtype=np.uint8)  # ~1.44 MB
    cache.put(100, 200, 100, 1000, 700, big)

    hit = cache.get_crop(100, 250, 150, 550, 450)
    assert hit is not None and hit.shape == (300, 300, 3) and int(hit[0, 0, 0]) == 77
    assert cache.get_crop(100, 150, 100, 550, 450) is None
    assert cache.pick_sample_frames(90, 120, [98, 101, 115], 250, 150, 550, 450, max_delta=2) == [100, 115]

    # Trigger LRU eviction across multiple large frames.
    for f in range(1, 12):
        cache.put(f, 0, 0, 800, 600, big.copy())
    assert cache._bytes <= cache._max_bytes
    assert cache.get_crop(100, 250, 150, 550, 450) is None


def test_roi_lock_handles_dynamic_background_and_rejects_different_text():
    base_bg = np.full((120, 240), 30, dtype=np.uint8)
    img1 = base_bg.copy()
    cv2.putText(img1, "SIGN ONE", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 250, 3)

    # Same sign strokes over a much brighter background (like a recap corner card).
    img_bright_bg = np.full((120, 240), 130, dtype=np.uint8)
    cv2.putText(img_bright_bg, "SIGN ONE", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3)

    # Different text at the exact same location.
    img_diff = base_bg.copy()
    cv2.putText(img_diff, "OTHER", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 250, 3)

    sig1 = _roi_lock_signature(img1)
    sig_bright = _roi_lock_signature(img_bright_bg)
    sig_diff = _roi_lock_signature(img_diff)

    assert _roi_lock_matches(sig1, sig_bright) is True
    assert _roi_lock_matches(sig1, sig_diff) is False


def test_mask_dialogue_in_crop_zeros_only_overlapping_dialogue():
    crop = np.full((200, 300, 3), 200, dtype=np.uint8)
    masked = _mask_dialogue_in_crop(crop, 100, 500, [(150, 620, 350, 700)])
    assert int(masked[10, 10, 0]) == 200
    assert int(masked[150, 100, 0]) == 0


def test_sign_gatekeeper_cpu_session_disables_spin_wait():
    if not gate_available():
        return
    gate = SignGatekeeper({"device": "cpu", "ocr_onnx_device": "cpu"})
    assert gate.provider == "CPUExecutionProvider"
    assert gate.intra_threads >= 1
    probs, hms = gate.predict_batch([np.zeros((GATE_H, GATE_W, 3), dtype=np.uint8)])
    assert probs.shape == (1,) and hms.shape == (1, 12, 20)


def test_scan_signs_fast_cpu_fallback_restores_cv_threads_and_tracks():
    class FakeCap:
        def __init__(self, *_a, **_kw):
            self.cur = 0
            self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.rectangle(self.frame, (420, 200), (580, 360), (240, 240, 240), -1)
            cv2.putText(self.frame, "SIGN", (435, 295), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 3)
        def get(self, p):
            return 1280 if p == 3 else (720 if p == 4 else 0)
        def set(self, _p, v):
            self.cur = int(v)
        def read(self):
            return True, self.frame.copy()
        def read_crop(self, x, y, w, h):
            return True, self.frame[y:y + h, x:x + w].copy()
        def release(self):
            pass

    class FakePool:
        mode = "cpu"
        def __init__(self):
            self.calls = 0
        def batch_signs(self, _lang, imgs, **_kw):
            self.calls += 1
            poly = [[420.0, 200.0], [580.0, 200.0], [580.0, 360.0], [420.0, 360.0]]
            return [[(poly, ("天河", 0.98))] for _ in imgs]

    import qiroocr.extraction.sign_scanner as ss
    old_cap = ss.AvCapture
    ss.AvCapture = FakeCap
    orig_threads = cv2.getNumThreads()
    try:
        info = SimpleNamespace(fps=25.0, num_frames=40, width=1280, height=720, timeline=None)
        cfg = {
            "lang": "ch",
            "device": "cpu",
            "ocr_onnx_device": "cpu",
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
        pool = FakePool()
        subs = scan_signs_fast("dummy.mp4", info, [], cfg, pool)
        assert len(subs) == 1
        assert subs[0].text == "天河"
        assert pool.calls >= 1
    finally:
        ss.AvCapture = old_cap
        assert cv2.getNumThreads() == orig_threads
