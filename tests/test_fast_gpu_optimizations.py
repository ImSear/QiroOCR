from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qiroocr.extraction import pipeline
from qiroocr.models import ExtractedSub, StyleSpec, Zone
from qiroocr.validation import runner


def _make_subtitle_video(path: Path, fps: float = 25.0, n_frames: int = 360) -> list[tuple[int, int, str]]:
    """Create a synthetic video with white subtitles across multiple spans (including midpoint)."""
    w, h = 480, 120
    # Spans: (start, end, label, draw_text)
    segments = [
        (10, 45, "SEG_A", "LINE ONE"),
        (60, 110, "SEG_B", "LINE TWO"),
        (150, 210, "SEG_C", "ACROSS SEAM"),  # crosses frame 180 (midpoint of 360)
        (240, 285, "SEG_D", "LINE FOUR"),
        (305, 345, "SEG_E", "LINE FIVE"),
    ]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :] = (20 + (i % 30), 25, 30)
        for s, e, _, txt in segments:
            if s <= i <= e:
                cv2.putText(frame, txt, (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6)
                cv2.putText(frame, txt, (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                break
        writer.write(frame)
    writer.release()
    return segments


class DeterministicPool:
    """Deterministic OCR pool reading by brightness/ratio and recording batch sizes."""

    def __init__(self, segments_by_sig=None) -> None:
        self.batch_sizes: list[int] = []
        self.status = {"device": "gpu"}
        self.reuse_cache = None
        self.reuse_kernels = False
        self.lock = threading.Lock()

    def get(self, lang: str):
        pool = self

        class _Proxy:
            def ocr(self, crop):
                return pool.batch(lang, [crop])

        return _Proxy()

    def batch(self, lang: str, images: list[np.ndarray]):
        with self.lock:
            self.batch_sizes.append(len(images))
        out = []
        for im in images:
            grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            lit = int((grey > 220).sum())
            # Distinguish stable text by white pixel counts in left vs right halves
            h, w = grey.shape
            left_lit = int((grey[:, : w // 2] > 220).sum())
            right_lit = int((grey[:, w // 2 :] > 220).sum())
            if lit < 80:
                out.append([])
                continue
            ratio = round((left_lit - right_lit) / max(1, lit), 2)
            # Stable label per visual segment
            txt = f"SUB_{int(round(lit / 40.0))}_{int(round(ratio * 10))}"
            box = [[10.0, 10.0], [float(w - 10), 10.0], [float(w - 10), float(h - 10)], [10.0, float(h - 10)]]
            out.append([[box, (txt, 0.99)]])
        return out

    def close(self) -> None:
        pass


def test_cross_frame_batch_parity(tmp_path: Path) -> None:
    vid = tmp_path / "synth.mp4"
    _make_subtitle_video(vid, n_frames=160)
    zone = Zone(name="Z1", x=0, y=0, w=480, h=120, style=StyleSpec(name="Z1"))
    base_cfg = {
        "frames_to_skip": 0,
        "conf_threshold": 75,
        "sim_threshold": 65,
        "lang": "ch",
        "time_start": "00:00:00",
        "time_end": "",
        "similar_image_threshold": 100,
        "similar_pixel_threshold": 25,
        "brightness_threshold": None,
        "device": "gpu",
        "drop_foreign_words": False,
        "recheck_frames": 4,
    }

    pool1 = DeterministicPool()
    with mock.patch.object(pipeline, "OcrPool", return_value=pool1):
        _, res1 = pipeline.extract(str(vid), [zone], dict(base_cfg, batch_size=1, ocr_chunks=1))

    pool16 = DeterministicPool()
    with mock.patch.object(pipeline, "OcrPool", return_value=pool16):
        _, res16 = pipeline.extract(str(vid), [zone], dict(base_cfg, batch_size=16, ocr_chunks=1))

    subs1 = res1[zone.id]
    subs16 = res16[zone.id]
    assert len(subs1) == len(subs16) >= 2
    assert any(b > 1 for b in pool16.batch_sizes), f"Esperado lote > 1, obtenido {pool16.batch_sizes}"
    for a, b in zip(subs1, subs16):
        assert (a.frame_start, a.frame_end, a.text) == (b.frame_start, b.frame_end, b.text)


def test_chunked_extraction_seam_merge(tmp_path: Path) -> None:
    vid = tmp_path / "seam.mp4"
    _make_subtitle_video(vid, n_frames=360)
    zone = Zone(name="Z1", x=0, y=0, w=480, h=120, style=StyleSpec(name="Z1"))
    cfg = {
        "frames_to_skip": 0,
        "conf_threshold": 75,
        "sim_threshold": 65,
        "lang": "ch",
        "time_start": "00:00:00",
        "time_end": "",
        "similar_image_threshold": 100,
        "similar_pixel_threshold": 25,
        "brightness_threshold": None,
        "device": "gpu",
        "drop_foreign_words": False,
        "batch_size": 16,
    }

    with mock.patch.object(pipeline, "OcrPool", side_effect=lambda *_a, **_kw: DeterministicPool()):
        _, res_single = pipeline.extract(str(vid), [zone], dict(cfg, ocr_chunks=1))
    with mock.patch.object(pipeline, "OcrPool", side_effect=lambda *_a, **_kw: DeterministicPool()):
        _, res_chunked = pipeline.extract(str(vid), [zone], dict(cfg, ocr_chunks=2))

    s1 = res_single[zone.id]
    s2 = res_chunked[zone.id]
    assert len(s1) == len(s2), f"single={[(x.frame_start,x.frame_end,x.text) for x in s1]} vs chunked={[(x.frame_start,x.frame_end,x.text) for x in s2]}"
    for a, b in zip(s1, s2):
        assert a.text == b.text
        assert abs(a.frame_start - b.frame_start) <= 2
        assert abs(a.frame_end - b.frame_end) <= 2


def test_concurrent_validate_all_parity(monkeypatch) -> None:
    subs = [
        ExtractedSub(
            zone_id="z",
            zone_name="Z",
            style_name="Default",
            frame_start=i * 20,
            frame_end=i * 20 + 15,
            text=f"LINE_{i}",
            paddle_text=f"LINE_{i}",
            confidence=0.92,
            best_frame=i * 20 + 7,
        )
        for i in range(6)
    ]

    class FakeCapture:
        def __init__(self, *_a, **_kw):
            self.timeline = SimpleNamespace(times=[k * 0.04 for k in range(300)])

        def release(self):
            pass

    class ThreadClient:
        backend = "onejev"

        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def ping(self):
            return "onejev-4b"

        def inspect(self, image, texts, language=None):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.02)
            with self.lock:
                self.active -= 1
            return {
                "has_text": 0.99,
                "text": texts[0],
                "reading_probability": 0.99,
                "kind": "dialogue",
                "kind_probability": 0.99,
                "language": "zh",
                "language_probability": 0.99,
                "language_probabilities": {"zh": 0.99, "en": 0.01},
            }

    monkeypatch.setattr("qiroocr.extraction.timeline.AvCapture", FakeCapture)
    monkeypatch.setattr("qiroocr.lens.crops.crop_for", lambda *_a, **_kw: np.zeros((32, 64, 3), dtype=np.uint8))

    import copy
    subs_seq = copy.deepcopy(subs)
    subs_par = copy.deepcopy(subs)
    zone = Zone(id="z", name="Z")
    cfg_seq = SimpleNamespace(
        validation={"enabled": True, "parallel": 1, "skip_confident": False, "simple_samples": 2, "auto_start": False},
        lens={},
    )
    cfg_par = SimpleNamespace(
        validation={"enabled": True, "parallel": 4, "skip_confident": False, "simple_samples": 2, "auto_start": False},
        lens={},
    )
    c_seq = ThreadClient()
    c_par = ThreadClient()
    runner.validate_all("fake.mp4", [zone], {"z": subs_seq}, cfg_seq, client=c_seq)
    runner.validate_all("fake.mp4", [zone], {"z": subs_par}, cfg_par, client=c_par)

    assert c_par.max_active >= 2, f"Expected concurrent dispatch, got max_active={c_par.max_active}"
    for a, b in zip(subs_seq, subs_par):
        assert (a.text, a.validation_status, a.flagged) == (b.text, b.validation_status, b.flagged)


def test_refine_boundaries_batched(monkeypatch) -> None:
    sub = ExtractedSub(
        zone_id="z",
        zone_name="Z",
        style_name="Default",
        frame_start=5,
        frame_end=15,
        text="HELLO",
        confidence=0.95,
        best_frame=10,
    )

    class FakeCap:
        def __init__(self, *_a, **_kw):
            self.timeline = SimpleNamespace(
                times=[k * 0.04 for k in range(30)],
                fps_num=25,
                fps_den=1,
                apply=lambda _s: None,
            )
            self._pos = 0

        def set(self, _prop, val):
            self._pos = int(val)

        def read(self):
            return True, np.full((60, 120, 3), self._pos, dtype=np.uint8)

        def release(self):
            pass

    class BatchPool:
        def __init__(self, *_a, **_kw):
            self.status = {"device": "gpu"}
            self.batch_calls = []

        def batch(self, lang, images):
            self.batch_calls.append(len(images))
            out = []
            for im in images:
                f = int(im[0, 0, 0])
                txt = "HELLO" if 4 <= f <= 16 else ""
                out.append([[[[0, 0], [10, 0], [10, 10], [0, 10]], (txt, 0.96)]] if txt else [])
            return out

        def close(self):
            pass

    pool_inst = BatchPool()
    monkeypatch.setattr("qiroocr.extraction.timeline.AvCapture", FakeCap)
    monkeypatch.setattr("qiroocr.extraction.paddle_runner.OcrPool", lambda *_a, **_kw: pool_inst)

    cfg = SimpleNamespace(
        globals={"device": "gpu", "frames_to_skip": 0, "batch_size": 16},
        validation={"enabled": True, "skip_clean_boundaries": False, "auto_correct": True},
        grouping={"stable_dialogues": False},
    )
    runner.refine_boundaries("fake.mp4", [Zone(id="z", name="Z", x=0, y=0, w=120, h=60)], {"z": [sub]}, cfg)
    assert any(c > 1 for c in pool_inst.batch_calls)
    assert (sub.frame_start, sub.frame_end) == (4, 16)


def test_gemini_validation_retries_and_falls_back_without_local_onejev(monkeypatch) -> None:
    subs = [
        ExtractedSub(
            zone_id="z",
            zone_name="Z",
            style_name="Default",
            frame_start=10,
            frame_end=25,
            text="你好世界",
            paddle_text="你好世界",
            confidence=0.95,
            best_frame=17,
        ),
        ExtractedSub(
            zone_id="z",
            zone_name="Z",
            style_name="Default",
            frame_start=40,
            frame_end=55,
            text="再见",
            paddle_text="再见",
            confidence=0.92,
            best_frame=47,
        ),
    ]

    class FakeCap:
        def __init__(self, *_a, **_kw):
            self.timeline = SimpleNamespace(times=[k * 0.04 for k in range(100)])

        def release(self):
            pass

    class GeminiFlakyClient:
        backend = "gemini"

        def __init__(self):
            self.calls_by_text: dict[str, int] = {}

        def ping(self):
            return "gemini-flash"

        def inspect(self, image, texts, language=None):
            t = texts[0]
            self.calls_by_text[t] = self.calls_by_text.get(t, 0) + 1
            if t == "你好世界" and self.calls_by_text[t] == 1:
                raise runner.ValidationUnavailable("429 transient")
            if t == "再见":
                raise runner.ValidationUnavailable("gemini outage")
            return {
                "has_text": 0.99,
                "text": t,
                "reading_probability": 0.99,
                "kind": "dialogue",
                "kind_probability": 0.99,
                "language": "zh",
                "language_probability": 0.99,
                "language_probabilities": {"zh": 0.99, "en": 0.01},
            }

    monkeypatch.setattr("qiroocr.extraction.timeline.AvCapture", FakeCap)
    monkeypatch.setattr("qiroocr.lens.crops.crop_for", lambda *_a, **_kw: np.zeros((32, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
    start_mock = mock.Mock(side_effect=AssertionError("LocalRuntime.start() must not be called for gemini"))
    monkeypatch.setattr(runner.LocalRuntime, "start", start_mock)

    cfg = SimpleNamespace(
        validation={"enabled": True, "backend": "gemini", "skip_confident": False, "simple_samples": 2, "auto_start": True},
        lens={},
    )
    runner.validate_all("fake.mp4", [Zone(id="z", name="Z")], {"z": subs}, cfg, client=GeminiFlakyClient())
    start_mock.assert_not_called()
    assert subs[0].validation_status == "confirmed"
    assert subs[0].text == "你好世界"
    assert subs[1].validation_status == "review"
    assert subs[1].text == "再见"
    assert "Paddle fallback" in subs[1].flagged


def test_resolve_chunks_12gb_returns_3(monkeypatch) -> None:
    spans = [(0, 1000)]
    with mock.patch("qiroocr.validation.runtime.detect_gpu_vram_mb", return_value=12227):
        assert pipeline._resolve_chunks({"ocr_chunks": "auto"}, False, 1000, -1, None, spans) == 3
    with mock.patch("qiroocr.validation.runtime.detect_gpu_vram_mb", return_value=8192):
        assert pipeline._resolve_chunks({"ocr_chunks": "auto"}, False, 1000, -1, None, spans) == 2
    with mock.patch("qiroocr.validation.runtime.detect_gpu_vram_mb", return_value=48000):
        assert pipeline._resolve_chunks({"ocr_chunks": "auto"}, False, 1000, -1, None, spans) == 4


def test_refine_boundaries_parallel_and_monotonic(monkeypatch) -> None:
    import copy

    subs_base = [
        ExtractedSub(
            zone_id="z",
            zone_name="Z",
            style_name="Default",
            frame_start=i * 10 + 1,
            frame_end=i * 10 + 8,
            text=f"T{i}",
            confidence=0.95,
            best_frame=i * 10 + 4,
        )
        for i in range(16)
    ]

    all_seeks: list[list[int]] = []

    class TrackedCap:
        def __init__(self, *_a, **_kw):
            self.timeline = SimpleNamespace(
                times=[k * 0.04 for k in range(250)],
                fps_num=25,
                fps_den=1,
                apply=lambda _s: None,
            )
            self._pos = 0
            self.seeks: list[int] = []
            all_seeks.append(self.seeks)

        def set(self, _prop, val):
            self._pos = int(val)
            self.seeks.append(self._pos)

        def read(self):
            return True, np.full((60, 120, 3), self._pos, dtype=np.uint8)

        def release(self):
            pass

    class TrackedPool:
        def __init__(self, *_a, **_kw):
            self.status = {"device": "gpu"}

        def batch(self, lang, images):
            out = []
            for im in images:
                f = int(im[0, 0, 0])
                # Each block i has text on [i*10 .. i*10+8] (expands 1 frame earlier than i*10+1)
                idx = f // 10
                lo = idx * 10
                hi = idx * 10 + 8
                if 0 <= idx < 16 and lo <= f <= hi:
                    out.append([[[[0, 0], [10, 0], [10, 10], [0, 10]], (f"T{idx}", 0.96)]])
                else:
                    out.append([])
            return out

        def close(self):
            pass

    monkeypatch.setattr("qiroocr.extraction.timeline.AvCapture", TrackedCap)
    monkeypatch.setattr("qiroocr.extraction.paddle_runner.OcrPool", lambda *_a, **_kw: TrackedPool())

    subs_seq = copy.deepcopy(subs_base)
    cfg_seq = SimpleNamespace(
        globals={"device": "gpu", "frames_to_skip": 0, "batch_size": 16, "ocr_chunks": "1"},
        validation={"enabled": True, "skip_clean_boundaries": False, "auto_correct": True},
        grouping={"stable_dialogues": False},
    )
    runner.refine_boundaries("fake.mp4", [Zone(id="z", name="Z", x=0, y=0, w=120, h=60)], {"z": subs_seq}, cfg_seq)

    all_seeks.clear()
    subs_par = copy.deepcopy(subs_base)
    cfg_par = SimpleNamespace(
        globals={"device": "gpu", "frames_to_skip": 0, "batch_size": 16, "ocr_chunks": "2"},
        validation={"enabled": True, "skip_clean_boundaries": False, "auto_correct": True},
        grouping={"stable_dialogues": False},
    )
    runner.refine_boundaries("fake.mp4", [Zone(id="z", name="Z", x=0, y=0, w=120, h=60)], {"z": subs_par}, cfg_par)

    assert len(all_seeks) == 2
    for seeks in all_seeks:
        assert len(seeks) > 0
        assert seeks == sorted(seeks), f"Backward seek detected: {seeks}"
    for a, b in zip(subs_seq, subs_par):
        assert (a.frame_start, a.frame_end, a.text) == (b.frame_start, b.frame_end, b.text)


def test_onejev_client_url_pool_round_robin(tmp_path: Path) -> None:
    from qiroocr.validation import client as vc

    base = "http://127.0.0.1:18999"
    vc.URL_POOLS[base] = ["http://127.0.0.1:18999", "http://127.0.0.1:19000"]
    try:
        c = vc.OneJevClient({"url": base, "cache_dir": str(tmp_path)})
        picked = [c.next_url() for _ in range(4)]
        assert picked == [
            "http://127.0.0.1:18999",
            "http://127.0.0.1:19000",
            "http://127.0.0.1:18999",
            "http://127.0.0.1:19000",
        ]
    finally:
        vc.URL_POOLS.pop(base, None)
    c2 = vc.OneJevClient({"url": base, "cache_dir": str(tmp_path)})
    assert c2.next_url() == base
