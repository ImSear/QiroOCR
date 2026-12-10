"""Tests for fast visual-continuity verification of adjacent similar dialogues."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.config import AppConfig
from qiroocr.extraction.stable_dialogues import (
    _visual_continuity_from_grays,
    verify_adjacent_similar_dialogues,
)
from qiroocr.models import ExtractedSub, StyleSpec, Zone
from qiroocr.validation.duplicates import remove_duplicates


def _draw_text_video(path: Path, frames_spec: list[tuple[str, int]], w: int = 640, h: int = 120, bg_pattern: bool = False) -> None:
    """Create a deterministic MP4 with optional background texture and crisp subtitle text."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    base_bg = np.full((h, w, 3), 45, dtype=np.uint8)
    if bg_pattern:
        for x in range(0, w, 16):
            cv2.line(base_bg, (x, 0), (x, h), (90, 90, 90), 2)
        noise = rng.integers(0, 15, size=(h, w, 3), dtype=np.uint8)
        base_bg = cv2.add(base_bg, noise)
    try:
        for text, luma in frames_spec:
            frame = base_bg.copy()
            if luma > 0:
                frame = np.clip(frame.astype(np.int32) + luma, 0, 255).astype(np.uint8)
            if text:
                cv2.putText(frame, text, (160, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(frame, text, (160, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (250, 250, 250), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def _sub(text: str, start: int, end: int, conf: float = 0.95, boxes=None, zone_id: str = "z1") -> ExtractedSub:
    default_box = [[[140.0, 25.0], [480.0, 25.0], [480.0, 95.0], [140.0, 95.0]]]
    return ExtractedSub(
        zone_id=zone_id,
        zone_name="Dialogues",
        style_name="Dialogues",
        frame_start=start,
        frame_end=end,
        text=text,
        confidence=conf,
        best_frame=start,
        paddle_text=text,
        boxes=boxes if boxes is not None else default_box,
    )


def test_tier1_merges_continuous_split_across_gap_without_ocr(tmp_path: Path) -> None:
    vid = tmp_path / "continuous_gap.mp4"
    spec = [("HELLO", 0)] * 25
    _draw_text_video(vid, spec)

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    a = _sub("HELLO", 2, 10, conf=0.88)
    b = _sub("HELLO", 14, 22, conf=0.85)
    by_zone = {"z1": [a, b]}

    class NeverCalledPool:
        def batch(self, *_a, **_k):
            raise AssertionError("Tier 1 should confirm without calling OCR")

    merged = verify_adjacent_similar_dialogues(str(vid), [zone], by_zone, AppConfig(), pool=NeverCalledPool(), fps=25.0)
    assert merged == 1
    assert not a.deleted and b.deleted
    assert (a.frame_start, a.frame_end) == (2, 22)
    assert a.validation["stable_join_evidence"][-1]["policy"] == "visual-continuity-v1"


def test_tier1_keeps_genuinely_repeated_dialogue_with_textured_bg(tmp_path: Path) -> None:
    vid = tmp_path / "repeated_empty_gap.mp4"
    spec = [("HELLO", 0)] * 10 + [("", 0)] * 5 + [("HELLO", 0)] * 10
    _draw_text_video(vid, spec, bg_pattern=True)

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    a = _sub("HELLO", 0, 9, conf=0.99)
    b = _sub("HELLO", 15, 24, conf=0.99)
    by_zone = {"z1": [a, b]}

    class NeverCalledPool:
        def batch(self, *_a, **_k):
            raise AssertionError("Tier 1 should reject clear empty gap without calling OCR")

    merged = verify_adjacent_similar_dialogues(str(vid), [zone], by_zone, AppConfig(), pool=NeverCalledPool(), fps=25.0)
    assert merged == 0
    assert not a.deleted and not b.deleted
    assert b.validation.get("gap_verified_empty") is True
    assert "continuity_checked" in b.validation

    # Re-running with skip_checked=True returns 0 without re-evaluating.
    assert verify_adjacent_similar_dialogues(str(vid), [zone], by_zone, AppConfig(), pool=NeverCalledPool(), fps=25.0, skip_checked=True) == 0


def test_tier1_merges_near_identical_touching_misread_and_picks_cleaner(tmp_path: Path) -> None:
    vid = tmp_path / "near_touching.mp4"
    spec = [("ABCDEF", 0)] * 24
    _draw_text_video(vid, spec)

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    a = _sub("将之——吞下", 2, 15, conf=0.92)
    b = _sub("将之一一吞下", 16, 22, conf=0.98)
    by_zone = {"z1": [a, b]}

    merged = verify_adjacent_similar_dialogues(str(vid), [zone], by_zone, AppConfig(), pool=None, fps=25.0)
    assert merged == 1
    live = [s for s in by_zone["z1"] if not s.deleted]
    assert len(live) == 1
    assert live[0].text == "将之一一吞下"
    assert (live[0].frame_start, live[0].frame_end) == (2, 22)


def test_tier2_ocr_disambiguates_ambiguous_touching_pair_vs_distinct_pair(tmp_path: Path) -> None:
    # Build two clips where visual NCC is moderate/ambiguous (~0.60 via partial occlusion in B):
    vid_same = tmp_path / "ambig_same.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_same), fourcc, 25.0, (640, 120))
    for idx in range(20):
        frame = np.full((120, 640, 3), 40, dtype=np.uint8)
        cv2.putText(frame, "ABCDEF", (160, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (250, 250, 250), 2, cv2.LINE_AA)
        if idx >= 10:
            # Bright moving bar over left glyphs drops NCC into ambiguous zone
            cv2.rectangle(frame, (150, 30), (235, 95), (210, 210, 210), -1)
        writer.write(frame)
    writer.release()

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    a = _sub("ABCDEF", 2, 9, conf=0.99)
    b = _sub("CDEF", 10, 18, conf=0.81)
    by_zone = {"z1": [a, b]}

    class ConfirmPool:
        def __init__(self):
            self.calls = 0

        def batch(self, _lang, crops):
            self.calls += 1
            return [[[[[0, 0], [10, 0], [10, 10], [0, 10]], ("ABCDEF", 0.94)]] for _ in crops]

    pool = ConfirmPool()
    merged = verify_adjacent_similar_dialogues(str(vid_same), [zone], by_zone, AppConfig(), pool=pool, fps=25.0)
    assert pool.calls == 1
    assert merged == 1
    live = [s for s in by_zone["z1"] if not s.deleted]
    assert len(live) == 1 and live[0].text == "ABCDEF"

    # Now a genuinely distinct pair where Tier 2 OCR reads different text on B -> MUST NOT merge.
    a2 = _sub("ABCDEF", 2, 9, conf=0.99)
    b2 = _sub("ABCXYZ", 10, 18, conf=0.97)
    by_zone2 = {"z1": [a2, b2]}

    class DistinctPool:
        def batch(self, _lang, crops):
            # Half frames read ABCDEF, half read ABCXYZ -> neither reads the same on B
            out = []
            for idx, _ in enumerate(crops):
                txt = "ABCDEF" if idx < 2 else "ABCXYZ"
                out.append([[[[0, 0], [10, 0], [10, 10], [0, 10]], (txt, 0.96)]])
            return out

    merged2 = verify_adjacent_similar_dialogues(str(vid_same), [zone], by_zone2, AppConfig(), pool=DistinctPool(), fps=25.0)
    assert merged2 == 0
    assert not a2.deleted and not b2.deleted


def test_stage_pair_never_merged_even_if_touching(tmp_path: Path) -> None:
    vid = tmp_path / "stage_pair.mp4"
    spec = [("AB", 0)] * 14 + [("ABCDEF", 0)] * 16
    _draw_text_video(vid, spec)

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    a = _sub("AB", 0, 13, conf=0.99)
    b = _sub("ABCDEF", 14, 29, conf=0.99)
    by_zone = {"z1": [a, b]}
    merged = verify_adjacent_similar_dialogues(str(vid), [zone], by_zone, AppConfig(), pool=None, fps=25.0)
    assert merged == 0
    assert not a.deleted and not b.deleted


def test_flash_gap_handled_safely_and_missing_video_noop() -> None:
    # Missing video returns 0 safely
    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=640, h=120, style=StyleSpec())
    assert verify_adjacent_similar_dialogues("does_not_exist_123.mp4", [zone], {"z1": [_sub("对", 1, 5), _sub("对", 7, 10)]}, AppConfig()) == 0

    # Pure bright flash in gap marks visual check as ambiguous (delegating to Tier 2), not fast-reject
    grays = {
        1: np.full((60, 120), 30, dtype=np.uint8),
        2: np.full((60, 120), 210, dtype=np.uint8),
        3: np.full((60, 120), 30, dtype=np.uint8),
    }
    cv2.putText(grays[1], "HI", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 245, 2)
    cv2.putText(grays[3], "HI", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 245, 2)
    vis = _visual_continuity_from_grays(grays, [1], [2], [3])
    assert vis["verdict"] == "ambiguous" and vis["flash_frames"] == [2]


def test_duplicates_folds_traditional_simplified() -> None:
    z = Zone(id="z1", x=0, y=0, w=200, h=100)
    a = _sub("够了", 10, 30, conf=0.98)
    b = _sub("夠了", 10, 30, conf=0.90)
    remove_duplicates([a, b], [z], auto=True)
    assert not a.deleted and b.deleted and b.removed_by == "duplicado verificado"
