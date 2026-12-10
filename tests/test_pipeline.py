"""Extraction pipeline: per-zone time ranges, grouping, and single-pass decoding.

OCR is stubbed with a mock returning crop dimensions so each zone's output and call
count can be verified without loading PaddleOCR.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from qiroocr.extraction.ocr_types import PredictedFrames

from qiroocr.extraction import pipeline
from qiroocr.extraction.pipeline import _group, _resolve_runs, _to_extracted, extract, probe
from qiroocr.models import StyleSpec, Zone

FAILURES: list[str] = []
W, H, FPS = 320, 240, 25.0


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


class FakeOcr:
    """Returns a bounding box whose text identifies the crop dimensions; tracks call count."""

    def __init__(self, pool: "FakePool") -> None:
        self._pool = pool

    def ocr(self, crop):
        h, w = crop.shape[:2]
        self._pool.calls.append((w, h))
        box = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
        return [[[box, (f"zone{w}x{h}", 0.9)]]]


class FakePool:
    def __init__(self, *_args, **_kwargs) -> None:
        self.calls: list[tuple[int, int]] = []
        self.langs: list[str] = []

    def get(self, lang: str):
        self.langs.append(lang)
        return FakeOcr(self)


def make_video(path: Path, frames: int = 250) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(frames):
        # Distinct pixel values per frame so image similarity skip never fires.
        frame = np.full((H, W, 3), (i * 7) % 255, np.uint8)
        cv2.putText(frame, str(i), (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def base_cfg() -> dict:
    return {
        "frames_to_skip": 0, "conf_threshold": 75, "sim_threshold": 65, "lang": "ch",
        "time_start": "00:00:00", "time_end": "", "similar_image_threshold": 0,
        "similar_pixel_threshold": 25, "brightness_threshold": None, "use_gpu": False,
        # Mock OCR returns Latin labels ("zone100x50"): this tests pipeline mechanics, not script filtering.
        "drop_foreign_words": False,
    }


def test_resolve_runs() -> None:
    print("\n[per-zone ranges and crop geometry]")
    info = pipeline.VideoInfo(path="x", fps=25.0, width=1920, height=1080, num_frames=1000)
    cfg = base_cfg()
    cfg["time_start"], cfg["time_end"] = "00:00:04", "00:00:20"

    global_zone = Zone(name="G", x=10, y=20, w=100, h=50)
    custom_zone = Zone(name="P", x=0, y=0, w=80, h=40, use_global_time=False,
                       time_start="00:00:10", time_end="00:00:12")
    runs = _resolve_runs([global_zone, custom_zone], cfg, info)

    check(len(runs) == 2, "returns both zone runs")
    check((runs[0].first, runs[0].last) == (100, 499), f"global runs 4 s to 20 s: "
                                                       f"{(runs[0].first, runs[0].last)}")
    check((runs[1].first, runs[1].last) == (250, 299), f"custom runs 10 s to 12 s: "
                                                       f"{(runs[1].first, runs[1].last)}")
    check((runs[0].x0, runs[0].y0, runs[0].x1, runs[0].y1) == (10, 20, 110, 70),
          "rect maps to crop coordinates")

    # Empty end reaches last frame.
    cfg["time_end"] = ""
    check(_resolve_runs([global_zone], cfg, info)[0].last == 999, "empty end reaches final frame")

    # Zone extending outside frame clamps to video bounds.
    oob = Zone(name="F", x=1900, y=1070, w=500, h=500)
    run = _resolve_runs([oob], cfg, info)[0]
    check((run.x1, run.y1) == (1920, 1080), "clamped to video dimensions")

    # Zero-area zone skipped safely.
    check(_resolve_runs([Zone(name="0", x=0, y=0, w=0, h=0)], cfg, info) == [],
          "zero-area zone ignored")

    # Start after end raises clear ValueError.
    bad = Zone(name="M", x=0, y=0, w=10, h=10, use_global_time=False,
               time_start="00:00:20", time_end="00:00:05")
    try:
        _resolve_runs([bad], cfg, info)
        check(False, "raises if start > end")
    except ValueError as exc:
        check("M" in str(exc), f"raises if start > end: {exc}")


def test_inherited_params() -> None:
    print("\n[zone inherits or overrides globals]")
    info = pipeline.VideoInfo(path="x", fps=25.0, width=1920, height=1080, num_frames=500)
    cfg = base_cfg()
    inherited = Zone(name="H", x=0, y=0, w=10, h=10)
    custom = Zone(name="P", x=0, y=0, w=10, h=10)
    custom.lang, custom.conf_threshold, custom.sim_threshold = "japan", 90, 40

    runs = _resolve_runs([inherited, custom], cfg, info)
    check(runs[0].lang == "ch" and abs(runs[0].conf - 0.75) < 1e-9,
          "unset fields inherit globals")
    check(runs[1].lang == "japan" and abs(runs[1].conf - 0.90) < 1e-9,
          "explicit overrides take precedence")
    check(runs[1].sim_threshold == 40, "similarity threshold overrides global")


def frames_with(texts: list[tuple[int, str, float]]) -> list[PredictedFrames]:
    out = []
    for index, text, conf in texts:
        box = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        data = [[[box, (text, conf)]]] if text else [[]]
        out.append(PredictedFrames(index, data, 0.5))
    return out


def test_grouping() -> None:
    print("\n[frame grouping into subtitles]")
    # Consecutive frames with matching text merge; blank gap splits them.
    frames = frames_with([
        (0, "hello world", 0.90),
        (1, "hello world", 0.95),
        (2, "", 0.0),
        (3, "next line", 0.88),
    ])
    subs = _group(frames, sim_threshold=65, fps=FPS)
    check(len(subs) == 2, f"two groups produced ({len(subs)})")
    check(subs[0].text == "hello world" and subs[0].index_start == 0,
          "first group merges consecutive frames")
    check(subs[1].text == "next line", "second group holds next text")

    # Picks text from highest-confidence frame.
    frames = frames_with([(0, "noisy text", 0.60), (1, "clean text", 0.99)])
    subs = _group(frames, sim_threshold=65, fps=FPS)
    check(subs[0].text == "clean text", "higher confidence frame wins")

    check(_group([], 65, FPS) == [], "empty input gives empty list")
    check(_group(frames_with([(0, "", 0.0)]), 65, FPS) == [],
          "blank frames produce no subtitles")


def test_to_extracted() -> None:
    print("\n[conversion to ExtractedSub]")
    zone = Zone(name="Dialogues", x=0, y=0, w=10, h=10, style=StyleSpec(name="Dialogues"))
    subs = _group(frames_with([(5, "sample", 0.62), (6, "sample", 0.94)]), 65, FPS)
    result = _to_extracted(zone, subs[0])

    check(result.zone_name == "Dialogues" and result.style_name == "Dialogues",
          "carries zone and style name")
    check(abs(result.confidence - 0.94) < 1e-9, "records peak confidence")
    check(result.best_frame == 6, "records best_frame index for Lens rereads")
    check(result.frame_start == 5 and result.frame_end == 6, "preserves frame range")
    check(len(result.boxes) == 1, "stores bounding boxes for tight crop")
    check(abs(result.start_seconds(FPS) - 0.2) < 1e-9, "computes start seconds from fps")
    check(abs(result.end_seconds(FPS) - 0.28) < 1e-9, "end time is exclusive (frame + 1)")


def test_single_pass() -> None:
    print("\n[two zones decoded in single pass]")
    original = pipeline.OcrPool
    pipeline.OcrPool = FakePool
    pools: list[FakePool] = []
    real_get = FakePool.get

    def spy(self, lang):
        if self not in pools:
            pools.append(self)
        return real_get(self, lang)

    FakePool.get = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            make_video(video, frames=250)
            info = probe(str(video))

            cfg = base_cfg()
            cfg["time_start"], cfg["time_end"] = "00:00:00", "00:00:04"   # frames 0-99
            a = Zone(name="A", x=0, y=0, w=100, h=50)
            b = Zone(name="B", x=0, y=100, w=60, h=30, use_global_time=False,
                     time_start="00:00:02", time_end="00:00:04")          # frames 50-99

            steps: list[tuple[int, int]] = []
            _, by_zone = extract(str(video), [a, b], cfg,
                                 progress=lambda ph, d, t, m: steps.append((d, t)))

        pool = pools[0]
        check(len(pools) == 1, "creates one shared OCR pool across zones")
        a_calls = [c for c in pool.calls if c == (100, 50)]
        b_calls = [c for c in pool.calls if c == (60, 30)]
        check(len(a_calls) == 100, f"zone A decoded on all 100 frames ({len(a_calls)})")
        check(len(b_calls) == 50, f"zone B decoded only on its 50 frames ({len(b_calls)})")

        check(steps and steps[-1][1] == 100,
              f"progress counts 100 decoded frames rather than 150 ({steps[-1][1]})")
        check(len(by_zone[a.id]) == 1 and by_zone[a.id][0].text == "zone100x50",
              "zone A receives its own text")
        check(len(by_zone[b.id]) == 1 and by_zone[b.id][0].text == "zone60x30",
              "zone B receives its own text")
        check(by_zone[b.id][0].frame_start >= 50, "zone B stays inside its range")
    finally:
        pipeline.OcrPool = original
        FakePool.get = real_get


def test_frames_to_skip() -> None:
    print("\n[frames to skip]")
    original = pipeline.OcrPool
    pipeline.OcrPool = FakePool
    pools: list[FakePool] = []
    real_get = FakePool.get

    def spy(self, lang):
        if self not in pools:
            pools.append(self)
        return real_get(self, lang)

    FakePool.get = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            make_video(video, frames=120)
            cfg = base_cfg()
            cfg["time_start"], cfg["time_end"] = "00:00:00", "00:00:04"   # 100 frames
            cfg["frames_to_skip"] = 4                                      # 1 in every 5 frames
            extract(str(video), [Zone(name="A", x=0, y=0, w=100, h=50)], cfg)
        check(len(pools[0].calls) == 20,
              f"skip=4 processes 1 in every 5 frames ({len(pools[0].calls)})")
    finally:
        pipeline.OcrPool = original
        FakePool.get = real_get


if __name__ == "__main__":
    test_resolve_runs()
    test_inherited_params()
    test_grouping()
    test_to_extracted()
    test_single_pass()
    test_frames_to_skip()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
