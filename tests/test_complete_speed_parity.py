"""Parity and correctness tests for Motor completo speed optimizations."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import sys
from types import SimpleNamespace
import threading

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.config import AppConfig
from qiroocr.extraction import pipeline
from qiroocr.extraction.paddle_runner import FastCpuOcr
from qiroocr.extraction.timeline import RoiCache, frame_luma
from qiroocr.models import ExtractedSub, StyleSpec, Zone
from qiroocr.validation import runner as val_runner


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: float = 25.0) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


def _make_sub_frame(w: int, h: int, text: str = "", bright: int = 250, bg_shift: int = 0) -> np.ndarray:
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    # Moving bright box strictly left of text area (w // 4 = 120) to stress box_srect stability.
    x_bg = 6 + ((bg_shift * 7) % max(10, (w // 4) - 28))
    cv2.rectangle(img, (x_bg, 8), (x_bg + 18, 28), (225, 225, 225), -1)
    if text:
        cv2.putText(img, text, (w // 4, int(h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, text, (w // 4, int(h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (bright, bright, bright), 2, cv2.LINE_AA)
    return img


def test_roi_cache_lru_eviction_and_thread_safety() -> None:
    cache = RoiCache(max_bytes=16 * 1024 * 1024)
    a = np.zeros((1024, 4096, 1), dtype=np.uint8)   # 4 MiB
    b = np.ones((1024, 4096, 1), dtype=np.uint8)    # 4 MiB
    c = np.full((1024, 4096, 1), 2, dtype=np.uint8) # 4 MiB
    d = np.full((1024, 4096, 1), 3, dtype=np.uint8) # 4 MiB
    e = np.full((1024, 4096, 1), 4, dtype=np.uint8) # 4 MiB (20 MiB > 16 MiB -> evicts LRU key 2)

    cache.put("z1", 1, a)
    cache.put("z1", 2, b)
    cache.put("z1", 3, c)
    cache.put("z1", 4, d)
    # Touch key 1 so key 2 becomes LRU.
    got1 = cache.get("z1", 1)
    assert got1 is not None and int(got1[0, 0, 0]) == 0

    cache.put("z1", 5, e)
    assert cache.get("z1", 2) is None
    assert cache.get("z1", 1) is not None
    assert cache.get("z1", 5) is not None

    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for k in range(40):
                arr = np.full((10, 32, 1), (tid + k) % 255, dtype=np.uint8)
                cache.put(f"z{tid % 2}", k, arr)
                cache.get(f"z{tid % 2}", k)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    cache.clear()
    assert cache.get("z1", 1) is None


def test_frame_luma_cv2_lut_and_p010le_parity() -> None:
    # Limited-range YUV -> full-range luma LUT parity across full [0..255] spectrum.
    y_plane = np.arange(256, dtype=np.uint8).reshape(16, 16)

    class _MemPlane(bytearray):
        def __new__(cls, buf: np.ndarray):
            obj = super().__new__(cls, np.ascontiguousarray(buf).tobytes())
            obj.width = buf.shape[1]
            obj.height = buf.shape[0]
            obj.line_size = buf.strides[0]
            return obj

    fake_yuv420 = SimpleNamespace(
        format=SimpleNamespace(name="yuv420p"),
        color_range=1,  # AVCOL_RANGE_MPEG (limited)
        width=16,
        height=16,
        planes=[_MemPlane(y_plane)],
    )

    out = frame_luma(fake_yuv420, 0, 0, 16, 16)
    expected = np.clip(np.rint((y_plane.astype(np.float32) - 16.0) * (255.0 / 219.0)), 0, 255).astype(np.uint8)
    assert out.shape == (16, 16) and out.dtype == np.uint8
    assert int(np.max(np.abs(out.astype(np.int16) - expected.astype(np.int16)))) <= 1

    # 10-bit p010le limited-range path (uint16 high 10 bits -> >> 8 + limited-range LUT).
    y16 = (np.linspace(16 * 4, 235 * 4, 256, dtype=np.uint16) << 6).reshape(16, 16)
    fake_p010 = SimpleNamespace(
        format=SimpleNamespace(name="p010le"),
        color_range=1,
        width=16,
        height=16,
        planes=[_MemPlane(y16)],
    )
    out10 = frame_luma(fake_p010, 2, 3, 14, 15)
    assert out10.shape == (12, 12) and out10.dtype == np.uint8
    exp10 = np.clip(np.rint(((y16[3:15, 2:14] >> 8).astype(np.float32) - 16.0) * (255.0 / 219.0)), 0, 255).astype(np.uint8)
    assert int(np.max(np.abs(out10.astype(np.int16) - exp10.astype(np.int16)))) <= 1


def test_fast_cpu_ocr_same_math_bound_exact_parity() -> None:
    rng = np.random.default_rng(42)
    ocr = FastCpuOcr.__new__(FastCpuOcr)
    ocr._cache = OrderedDict()
    ocr._images = []
    ocr.CACHE_DIFF = 0.06
    ocr.cache_diff = 0.06

    for _ in range(120):
        a = rng.random((24, 180)) > rng.uniform(0.65, 0.98)
        b = a.copy()
        flip = rng.random((24, 180)) < rng.uniform(0.0, 0.25)
        b ^= flip
        union = int((a | b).sum())
        ref = union >= 40 and int((a ^ b).sum()) / union <= 0.06
        assert ocr._same(a, b, 40) == ref
        assert ocr._same(a, b, 40, a_sum=int(np.count_nonzero(a)), b_sum=int(np.count_nonzero(b))) == ref


def test_stride_plateau_fade_and_binary_backfill_parity(tmp_path: Path) -> None:
    vid = tmp_path / "stride_backfill.mp4"
    w, h = 480, 96
    frames: list[np.ndarray] = []
    # 0..34: empty with moving bright square
    for i in range(35):
        frames.append(_make_sub_frame(w, h, "", bg_shift=i))
    # 35..38: 4-frame fade-in of "HELLO"
    for b in (110, 155, 195, 235):
        frames.append(_make_sub_frame(w, h, "HELLO", bright=b, bg_shift=35))
    # 39..110: steady "HELLO" with moving outside square (72 frames)
    for i in range(72):
        frames.append(_make_sub_frame(w, h, "HELLO", bright=250, bg_shift=i))
    # 111..114: 4-frame fade-out
    for b in (210, 165, 115, 70):
        frames.append(_make_sub_frame(w, h, "HELLO", bright=b, bg_shift=111))
    # 115..239: empty (125 frames, total 240 >= 200 so stride3 activates!)
    for i in range(125):
        frames.append(_make_sub_frame(w, h, "", bg_shift=i))
    _write_synthetic_video(vid, frames)

    class _FakePool:
        def __init__(self) -> None:
            self.status = {"device": "gpu:dml:0"}
            self.calls: list[int] = []

        def get(self, _lang: str):
            return self

        def batch(self, _lang: str, images: list[np.ndarray]):
            self.calls.append(len(images))
            out = []
            for img in images:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                mid = gray[:, w // 4: (3 * w) // 4]
                if int((mid > 125).sum()) >= 25:
                    out.append([([[w // 4, 20], [(3 * w) // 4, 20], [(3 * w) // 4, 80], [w // 4, 80]], ("HELLO", 0.97))])
                else:
                    out.append([])
            return out

        def close(self) -> None:
            pass

    zone = Zone(id="z", name="D", x=0, y=0, w=w, h=h, enabled=True, style=StyleSpec(name="D"))
    cfg_s1 = {"lang": "es", "conf_threshold": 50, "sim_threshold": 80, "change_detect": "mask", "recheck_frames": 6, "batch_size": 16, "similar_image_threshold": 100}
    cfg_s3 = {"lang": "es", "conf_threshold": 50, "sim_threshold": 80, "change_detect": "mask", "recheck_frames": 12, "batch_size": 24, "similar_image_threshold": 100}

    p1 = _FakePool()
    roi_cache = RoiCache()
    ocr_cache: dict = {}
    _, r1 = pipeline.extract(str(vid), [zone], cfg_s1, shared_pool=p1, keep_pool_open=True)
    p3 = _FakePool()
    _, r3 = pipeline.extract(str(vid), [zone], cfg_s3, shared_pool=p3, keep_pool_open=True, roi_cache=roi_cache, ocr_frame_cache=ocr_cache)

    s1 = r1["z"]
    s3 = r3["z"]
    assert len(s1) == 1 and len(s3) == 1
    assert s1[0].text == "HELLO" and s3[0].text == "HELLO"
    assert abs(s1[0].frame_start - s3[0].frame_start) <= 1
    assert abs(s1[0].frame_end - s3[0].frame_end) <= 1
    assert len(ocr_cache) > 0
    assert roi_cache.get("z", s3[0].frame_start) is not None


def test_refine_boundaries_zero_seek_with_roi_and_ocr_caches(tmp_path: Path) -> None:
    vid = tmp_path / "refine_cache.mp4"
    w, h = 320, 80
    frames = [_make_sub_frame(w, h, "") for _ in range(10)]
    frames += [_make_sub_frame(w, h, "WORLD") for _ in range(15)]
    frames += [_make_sub_frame(w, h, "") for _ in range(10)]
    _write_synthetic_video(vid, frames)

    roi_cache = RoiCache()
    ocr_cache: dict[tuple[str, int], tuple[str, float]] = {}
    for fidx in range(35):
        roi_cache.put("z", fidx, frames[fidx])
        if 10 <= fidx <= 24:
            ocr_cache[("z", fidx)] = ("WORLD", 0.99)
        else:
            ocr_cache[("z", fidx)] = ("", 0.0)

    # Start shifted by +1/-1 intentionally; refine_boundaries should restore [10..24] cleanly from caches!
    sub = ExtractedSub(
        zone_id="z", zone_name="D", style_name="D",
        text="WORLD", paddle_text="WORLD",
        frame_start=11, frame_end=23, best_frame=17,
        confidence=0.98,
    )
    cfg = AppConfig.load()
    cfg.globals["device"] = "cpu"
    cfg.validation["enabled"] = True
    cfg.validation["refine_window_frames"] = 4
    zone = Zone(id="z", name="D", x=0, y=0, w=w, h=h, enabled=True, style=StyleSpec(name="D"))

    class _NoOcrPool:
        status = {"device": "cpu"}
        def batch(self, _lang, imgs):
            raise AssertionError(f"OCR should not be called when ocr_frame_cache hits ({len(imgs)} imgs)")
        def close(self):
            pass

    val_runner.refine_boundaries(
        str(vid), [zone], {"z": [sub]}, cfg, shared_pool=_NoOcrPool(),
        roi_cache=roi_cache, ocr_frame_cache=ocr_cache,
    )
    assert sub.frame_start == 10
    assert sub.frame_end == 24


def test_to_extracted_majority_consensus_prefers_recurrent_reading() -> None:
    from qiroocr.extraction.ocr_types import PredictedFrames, PredictedSubtitle

    box = [[10, 10], [200, 10], [200, 40], [10, 40]]

    def _pf(idx: int, end_idx: int, text: str, conf: float) -> PredictedFrames:
        pf = PredictedFrames(idx, [[(box, (text, conf))]], 0.5)
        pf.end_index = end_idx
        return pf

    # 7/8 frames read "¿por qué", 1 glitch frame reads "&por qué" with slightly higher score (0.994 vs 0.990).
    frames = [
        _pf(100, 109, "¿por qué", 0.990),
        _pf(110, 111, "&por qué", 0.994),
        _pf(112, 129, "¿por qué", 0.991),
        _pf(130, 149, "¿por qué", 0.989),
    ]
    sub = PredictedSubtitle(frames, 80)
    zone = Zone(id="z", name="D", x=0, y=0, w=320, h=60, enabled=True, style=StyleSpec(name="D"))
    extracted = pipeline._to_extracted(zone, sub)
    assert extracted.text == "¿por qué"
    assert extracted.candidates[0]["text"] == "¿por qué"


def test_fp16_model_path_and_provider_gating(tmp_path: Path, monkeypatch) -> None:
    from qiroocr.extraction import onnx_ocr

    fp32 = tmp_path / "ch_PP-OCRv5_rec_server.onnx"
    fp16 = tmp_path / "ch_PP-OCRv5_rec_server_fp16.onnx"
    fp32.write_bytes(b"fp32")
    monkeypatch.setattr(onnx_ocr, "model_path", lambda _kind: fp32)
    assert onnx_ocr.fp16_model_path("rec") == fp32
    fp16.write_bytes(b"fp16")
    assert onnx_ocr.fp16_model_path("rec") == fp16

    monkeypatch.delenv("QIRO_OCR_FP16", raising=False)
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec") is False
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec_latin") is False
    monkeypatch.setenv("QIRO_OCR_FP16", "1")
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec") is True
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec_latin") is True
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec_en") is False
    assert onnx_ocr._use_fp16_rec("DmlExecutionProvider", "rec") is False
    assert onnx_ocr._use_fp16_rec("CPUExecutionProvider", "rec") is False
    monkeypatch.setenv("QIRO_OCR_FP16", "0")
    assert onnx_ocr._use_fp16_rec("CUDAExecutionProvider", "rec") is False


def test_open_hw_decoder_fallback_and_nv12_crop_parity(monkeypatch) -> None:
    from qiroocr.extraction import timeline

    fhd_stream = SimpleNamespace(codec_context=SimpleNamespace(name="h264", width=1920, height=1080, extradata=b""))
    monkeypatch.setenv("QIRO_HW_DECODE", "0")
    assert timeline.open_hw_decoder(fhd_stream) is None
    monkeypatch.setenv("QIRO_HW_DECODE", "auto")
    assert timeline.open_hw_decoder(fhd_stream) is None

    unk_stream = SimpleNamespace(codec_context=SimpleNamespace(name="vp9", width=3840, height=2160, extradata=b""))
    monkeypatch.setenv("QIRO_HW_DECODE", "1")
    assert timeline.open_hw_decoder(unk_stream) is None

    # Validate nv12 planar ROI crop matches full BGR conversion on synthetic frame.
    h, w = 16, 16
    y_plane = np.full((h, w), 180, dtype=np.uint8)
    uv_plane = np.full((h // 2, w), 128, dtype=np.uint8)

    class _P(bytearray):
        def __new__(cls, arr):
            obj = super().__new__(cls, np.ascontiguousarray(arr).tobytes())
            obj.width = arr.shape[1]
            obj.height = arr.shape[0]
            obj.line_size = arr.strides[0]
            return obj

    fake_nv12 = SimpleNamespace(
        format=SimpleNamespace(name="nv12"),
        width=w,
        height=h,
        planes=[_P(y_plane), _P(uv_plane)],
        to_ndarray=lambda format="bgr24": cv2.cvtColor(np.concatenate([y_plane, uv_plane]), cv2.COLOR_YUV2BGR_NV12),
    )
    crop = timeline.frame_bgr(fake_nv12, 2, 4, 14, 12)
    full = fake_nv12.to_ndarray(format="bgr24")[4:12, 2:14]
    assert crop.shape == (8, 12, 3)
    assert np.array_equal(crop, full)
