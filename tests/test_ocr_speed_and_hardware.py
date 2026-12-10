from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qiroocr.extraction import hardware, onnx_ocr, pipeline, stable_dialogues
from qiroocr.extraction.paddle_runner import FastCpuOcr, OcrPool
from qiroocr.extraction.timeline import AvCapture
from qiroocr.models import ExtractedSub, StyleSpec, Zone


def _make_synth_video(path: Path, n_frames: int = 180, fps: float = 25.0) -> None:
    w, h = 480, 160
    segments = [
        (12, 42, "HELLO WORLD"),
        (75, 110, "SECOND LINE"),
        (140, 168, "THIRD SUB"),
    ]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), (22 + (i % 25), 30, 35), dtype=np.uint8)
        for s, e, txt in segments:
            if s <= i <= e:
                cv2.putText(frame, txt, (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
                cv2.putText(frame, txt, (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                break
        writer.write(frame)
    writer.release()


def test_hardware_profiles_cover_all_tiers() -> None:
    hw_rtx = {
        "physical_cores": 8, "logical_cores": 16, "ram_mb": 32768,
        "cuda_name": "RTX 5070", "cuda_vram_mb": 12227,
        "adapters": ["NVIDIA GeForce RTX 5070"], "has_dml": True, "has_discrete_gpu": True,
    }
    hw_amd_igpu = {
        "physical_cores": 8, "logical_cores": 16, "ram_mb": 16384,
        "cuda_name": "", "cuda_vram_mb": 0,
        "adapters": ["AMD Radeon(TM) Graphics"], "has_dml": True, "has_discrete_gpu": False,
    }
    hw_cpu_pc = {
        "physical_cores": 8, "logical_cores": 16, "ram_mb": 24576,
        "cuda_name": "", "cuda_vram_mb": 0,
        "adapters": [], "has_dml": False, "has_discrete_gpu": False,
    }
    hw_laptop = {
        "physical_cores": 4, "logical_cores": 8, "ram_mb": 8192,
        "cuda_name": "", "cuda_vram_mb": 0,
        "adapters": ["Intel UHD Graphics"], "has_dml": True, "has_discrete_gpu": False,
    }

    rtx_auto = hardware.resolve_perf_profile({"perf_profile": "auto"}, hw_rtx)
    rtx_max = hardware.resolve_perf_profile({"perf_profile": "max"}, hw_rtx)
    assert rtx_auto["ocr_chunks"] == 3 and rtx_auto["batch_size"] >= 16
    assert rtx_max["batch_size"] == 32

    igpu_bal = hardware.resolve_perf_profile({"perf_profile": "balanced"}, hw_amd_igpu)
    assert igpu_bal["ocr_chunks"] == 2 and igpu_bal["batch_size"] == 16

    cpu_max = hardware.resolve_perf_profile({"perf_profile": "max", "device": "cpu"}, hw_cpu_pc)
    assert cpu_max["ocr_chunks"] == 3 and cpu_max["cpu_intra_threads"] >= 2

    lap = hardware.resolve_perf_profile({"perf_profile": "laptop", "device": "cpu"}, hw_laptop)
    assert lap["ocr_chunks"] == 1
    assert lap["cpu_intra_threads"] == 3
    assert lap["lens_workers"] <= 2


def test_frame_view_luma_and_crop_parity(tmp_path: Path) -> None:
    vid = tmp_path / "fv.mp4"
    _make_synth_video(vid, n_frames=30)
    cap = AvCapture(str(vid))
    try:
        cap.set(1, 20)
        ok, fv = cap.read_view()
        assert ok and fv is not None
        full = fv.full_bgr()
        crop_ref = full[60:150, 20:440]
        gray_ref = cv2.cvtColor(crop_ref, cv2.COLOR_BGR2GRAY)
        luma_fast = fv.luma(20, 60, 440, 150)
        bgr_fast = fv.crop_bgr(20, 60, 440, 150)
        assert luma_fast.shape == gray_ref.shape
        assert bgr_fast.shape == crop_ref.shape
        assert np.abs(luma_fast.astype(int) - gray_ref.astype(int)).mean() < 3.0
        assert np.abs(bgr_fast.astype(int) - crop_ref.astype(int)).max() <= 2
    finally:
        cap.release()


def test_onnx_batch_parity_cpu() -> None:
    if not onnx_ocr.available():
        return
    crops = []
    for txt in ("QIRO ONE", "QIRO TWO", ""):
        im = np.full((100, 960, 3), 30, np.uint8)
        if txt:
            cv2.putText(im, txt, (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 6)
            cv2.putText(im, txt, (100, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)
        crops.append(im)

    det = onnx_ocr.OnnxDetection("CPUExecutionProvider", batch_size=1)
    rec = onnx_ocr.OnnxRecognition("CPUExecutionProvider", batch_size=1)
    d1 = det.predict(crops, batch_size=1)
    db = det.predict(crops, batch_size=4)
    assert len(d1) == len(db) == 3
    assert db[2]["dt_polys"] == []

    line_crops = [crops[0][15:90, 80:520], crops[1][15:90, 80:520]]
    r1 = rec.predict(line_crops, batch_size=1)
    rb = rec.predict(line_crops, batch_size=4)
    assert [x["rec_text"] for x in r1] == [x["rec_text"] for x in rb]


def test_fast_cpu_ocr_intra_batch_dedup() -> None:
    ocr = FastCpuOcr.__new__(FastCpuOcr)
    from collections import OrderedDict
    ocr.backend = "onnx-cpu"
    ocr._lock = threading.Lock()
    ocr._infer_lock = threading.Lock()
    ocr._cache = OrderedDict()
    ocr._images = []
    ocr.hits = 0
    ocr.misses = 0
    ocr.image_hits = 0
    ocr.det_batch_size = 16
    ocr.rec_batch_size = 16

    im = np.full((80, 400, 3), 25, np.uint8)
    cv2.putText(im, "SAME TEXT", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
    cv2.putText(im, "SAME TEXT", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    im2 = im.copy()
    im2[0, 0] = (10, 20, 30)  # tiny background change so image signature differs or matches

    det_calls = []
    rec_calls = []
    ocr.det = SimpleNamespace(predict=lambda imgs: (det_calls.append(len(imgs)), [{"dt_polys": [[[25, 20], [310, 20], [310, 65], [25, 65]]]} for _ in imgs])[1])
    ocr.rec = SimpleNamespace(predict=lambda cs: (rec_calls.append(len(cs)), [{"rec_text": "SAME TEXT", "rec_score": 0.99} for _ in cs])[1])

    out = ocr.predict([im, im.copy(), im2])
    assert len(out) == 3
    assert all(r["rec_texts"] == ["SAME TEXT"] for r in out)
    # Image cache + intra-batch line dedup ensures rec runs at most once!
    assert sum(rec_calls) <= 1


def test_deferred_empty_probe_batch_parity(tmp_path: Path) -> None:
    vid = tmp_path / "empty_probe.mp4"
    _make_synth_video(vid, n_frames=240)
    zone = Zone(name="Z1", x=0, y=50, w=480, h=110, style=StyleSpec(name="Z1"))
    base_cfg = {
        "frames_to_skip": 0, "conf_threshold": 75, "sim_threshold": 65,
        "lang": "ch", "time_start": "00:00:00", "time_end": "",
        "similar_image_threshold": 100, "similar_pixel_threshold": 25,
        "brightness_threshold": None, "device": "gpu",
        "drop_foreign_words": False, "recheck_frames": 12,
    }

    class SynthPool:
        def __init__(self):
            self.batch_sizes = []
            self.status = {"device": "gpu"}
            self.reuse_cache = None
            self.reuse_kernels = False

        def get(self, lang):
            pool = self
            return SimpleNamespace(ocr=lambda c: pool.batch(lang, [c]))

        def batch(self, lang, images):
            self.batch_sizes.append(len(images))
            out = []
            for im in images:
                grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                lit = int((grey > 220).sum())
                if lit < 80:
                    out.append([])
                else:
                    h, w = grey.shape
                    box = [[10.0, 10.0], [float(w - 10), 10.0], [float(w - 10), float(h - 10)], [10.0, float(h - 10)]]
                    out.append([[box, (f"TXT_{round(lit / 60)}", 0.99)]])
            return out

        def close(self):
            pass

    p1 = SynthPool()
    with mock.patch.object(pipeline, "OcrPool", return_value=p1):
        _, res1 = pipeline.extract(str(vid), [zone], dict(base_cfg, batch_size=1, ocr_chunks=1))

    p16 = SynthPool()
    with mock.patch.object(pipeline, "OcrPool", return_value=p16):
        _, res16 = pipeline.extract(str(vid), [zone], dict(base_cfg, batch_size=16, ocr_chunks=1))

    assert any(b > 4 for b in p16.batch_sizes), f"Expected large batched empty+text flushes, got {p16.batch_sizes}"
    s1, s16 = res1[zone.id], res16[zone.id]
    assert [(s.frame_start, s.frame_end, s.text) for s in s1] == [(s.frame_start, s.frame_end, s.text) for s in s16]


def test_stable_dialogues_verify_gap_batched(tmp_path: Path) -> None:
    vid = tmp_path / "gap.mp4"
    _make_synth_video(vid, n_frames=60)
    cap = AvCapture(str(vid))
    zone = Zone(id="z", name="Z", x=0, y=50, w=480, h=110)
    left = ExtractedSub(zone_id="z", zone_name="Z", style_name="Z", frame_start=12, frame_end=20, text="HELLO", confidence=0.99, best_frame=15)
    right = ExtractedSub(zone_id="z", zone_name="Z", style_name="Z", frame_start=24, frame_end=35, text="HELLO", confidence=0.99, best_frame=28)
    calls = []

    class BatchPool:
        def batch(self, lang, images):
            calls.append(len(images))
            return [[[[[0, 0], [10, 0], [10, 10], [0, 10]], ("HELLO", 0.99)]] for _ in images]

    try:
        ev = stable_dialogues.verify_gap(cap, BatchPool(), zone, left, right, [], SimpleNamespace(globals={"lang": "ch"}))
        assert ev["confirmed"] is True
        assert calls == [5]
    finally:
        cap.release()


def test_ui_accessibility_names() -> None:
    from PySide6.QtWidgets import QApplication
    from qiroocr.config import AppConfig
    from qiroocr.settings_dialog import SettingsPage

    app = QApplication.instance() or QApplication(sys.argv)
    page = SettingsPage(AppConfig())
    assert page._perf_profile.accessibleName()
    assert page._device.accessibleName()
    assert page._gpu_btn.accessibleName()
    page.close()
