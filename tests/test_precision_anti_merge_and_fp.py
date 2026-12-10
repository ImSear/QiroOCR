"""Precision tests: anti-merge protection for repeated/recentered dialogues, scene text separation,
per-zone typographic filtering, and visual rejection safety.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.config import AppConfig
from qiroocr.extraction import grouping, pipeline
from qiroocr.extraction.credits import clean_ending, drop_credits
from qiroocr.extraction.ocr_types import PredictedFrames
from qiroocr.extraction.paddle_runner import FastCpuOcr
from qiroocr.extraction.postprocess import merge_similar, normalize_script
from qiroocr.extraction.stable_dialogues import join_stable_dialogues
from qiroocr.extraction.writer import exportable
from qiroocr.extraction.zone_filter import analyze_zone_style
from qiroocr.models import ExtractedSub, StyleSpec, Zone
from qiroocr.validation.noise import reject_visual_non_dialogue


def _pf(index: int, text: str | None = None, conf: float = 0.96, box=None) -> PredictedFrames:
    if not text:
        return PredictedFrames(index, [[]], 0.75)
    b = box or [[100.0, 20.0], [240.0, 20.0], [240.0, 80.0], [100.0, 80.0]]
    return PredictedFrames(index, [[[b, (text, conf)]]], 0.75)


def _sub(
    text: str,
    start: int,
    end: int,
    conf: float = 0.96,
    zone_id: str = "z1",
    zone_name: str = "Dialogues",
    boxes=None,
    **kw,
) -> ExtractedSub:
    return ExtractedSub(
        zone_id=zone_id,
        zone_name=zone_name,
        style_name=zone_name,
        frame_start=start,
        frame_end=end,
        text=text,
        confidence=conf,
        best_frame=start,
        paddle_text=text,
        boxes=boxes if boxes is not None else [[[500, 20], [700, 20], [700, 80], [500, 80]]],
        **kw,
    )


def test_repeated_papa_with_120ms_empty_gap_stays_two_lines():
    # "Papá" (frames 10..15) -> 3 empty frames (16, 17, 18 = 120 ms @ 25 fps) -> "Papá" (19..24)
    # Note: the index span between frame_end=15 and frame_start=19 is 4 (<= max_gap_s=0.30s -> 7.5 frames).
    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=1200, h=100, style=StyleSpec(name="Dialogues"))
    frames = [
        *[_pf(f, "Papá") for f in range(10, 16)],
        *[_pf(f, None) for f in range(16, 19)],
        *[_pf(f, "Papá") for f in range(19, 25)],
    ]
    grouped = pipeline._group(frames, 65, 25.0)
    assert len(grouped) == 2, f"_group must keep 2 separate subtitles, got {len(grouped)}"

    extracted = [pipeline._to_extracted(zone, g) for g in grouped]
    assert extracted[1].validation.get("gap_before_empty_frames") == 3

    merged = merge_similar(extracted, threshold=0.80, max_gap_frames=4, stage_frames=11)
    assert len(merged) == 2, f"merge_similar must not merge across real empty gap, got {len(merged)}"

    cfg = AppConfig()
    joined = join_stable_dialogues(merged, 25.0, cfg, lambda *a: {"confirmed": False})
    assert joined == 0
    assert merged[1].validation.get("gap_verified_empty") is True

    applied, suggestions = grouping.group_all(merged, 25.0, cfg)
    assert applied == 0 and suggestions == []
    assert [s.text for s in exportable(merged)] == ["Papá", "Papá"]


def test_single_frame_ocr_dropout_still_merges_papa():
    # A single-frame OCR dropout (frame 15) within a continuous utterance may still merge.
    frames = [
        *[_pf(f, "Papá") for f in range(10, 15)],
        _pf(15, None),
        *[_pf(f, "Papá") for f in range(16, 22)],
    ]
    grouped = pipeline._group(frames, 65, 25.0)
    assert len(grouped) == 1 and grouped[0].text == "Papá"


def test_long_utterance_with_tail_flicker_still_merges():
    # Regression: "啊" 1.5 s (35 frames) + 2-frame gap + 1-frame tail flicker still merges.
    cfg = AppConfig()
    subs = [_sub("啊", 100, 134), _sub("啊", 137, 137)]
    applied, suggestions = grouping.group_all(subs, 25.0, cfg)
    assert applied == 1 and suggestions == []
    assert len(exportable(subs)) == 1
    assert (exportable(subs)[0].frame_start, exportable(subs)[0].frame_end) == (100, 137)


def test_verified_empty_gap_blocks_even_short_utterances():
    cfg = AppConfig()
    a = _sub("啊", 100, 102)
    b = _sub("啊", 106, 108)
    joined = join_stable_dialogues([a, b], 25.0, cfg, lambda *args: {"confirmed": False})
    assert joined == 0 and b.validation.get("gap_verified_empty") is True
    applied, suggestions = grouping.group_all([a, b], 25.0, cfg)
    assert applied == 0 and suggestions == []
    assert len(exportable([a, b])) == 2


def test_fast_ocr_lines_separates_offset_side_card_and_merges_same_line():
    ocr = FastCpuOcr.__new__(FastCpuOcr)
    # Side card y=[5, 57], h=52, cy=31 vs centered dialogue y=[21, 68], h=47, cy=44.5.
    card = [[67.0, 5.0], [494.0, 5.0], [494.0, 57.0], [67.0, 57.0]]
    dlg_left = [[511.0, 21.0], [640.0, 21.0], [640.0, 68.0], [511.0, 68.0]]
    dlg_right = [[665.0, 22.0], [788.0, 22.0], [788.0, 68.0], [665.0, 68.0]]
    boxes = ocr._lines([card, dlg_left, dlg_right], 1093, 84)
    assert len(boxes) == 2, f"Must separate side card from dialogue and join dlg_left+dlg_right: {boxes}"
    assert boxes[0][2] < 520 and boxes[1][0] > 490


def test_zone_style_filter_adaptive_vs_multi_baseline():
    # Stable dialogue-like zone: h=60, cy=44.5
    stable_box = [[[500, 14.5], [700, 14.5], [700, 74.5], [500, 74.5]]]
    subs_stable = [
        _sub(f"台词{i}", i * 50, i * 50 + 25, zone_id="z_dlg", zone_name="Dialogues", boxes=stable_box)
        for i in range(18)
    ]
    # Vertically displaced short flash (cy=26.5, y_off=18, dur=1): discarded reversibly.
    flash_off = _sub(
        "行者",
        950,
        950,
        zone_id="z_dlg",
        zone_name="Dialogues",
        boxes=[[[610, 7.0], [650, 7.0], [650, 46.0], [610, 46.0]]],
    )
    # Long anomalous-size sign (dur=25): not auto-deleted alone, marked zone_outlier.
    long_off = _sub(
        "双市之战",
        1000,
        1024,
        zone_id="z_dlg",
        zone_name="Dialogues",
        boxes=[[[580, 0.0], [710, 0.0], [710, 108.0], [580, 108.0]]],
    )
    subs_stable.extend([flash_off, long_off])

    # Multi-position trailer zone (Dialogues2): mixes y≈63 and y≈87 -> NOT tight_y, keeps y=87.
    trailer_subs = []
    for i in range(18):
        cy = 63.0 if i % 2 == 0 else 87.0
        box = [[[500, cy - 30], [700, cy - 30], [700, cy + 30], [500, cy + 30]]]
        trailer_subs.append(_sub(f"预告{i}", i * 40, i * 40 + 20, zone_id="z_trl", zone_name="Dialogues2", boxes=box))
    trailer_flash_mid = _sub(
        "这里",
        900,
        902,
        zone_id="z_trl",
        zone_name="Dialogues2",
        boxes=[[[500, 56.0], [700, 56.0], [700, 118.0], [500, 118.0]]],
    )
    trailer_subs.append(trailer_flash_mid)

    by_zone = {"z_dlg": subs_stable, "z_trl": trailer_subs}
    removed = analyze_zone_style(by_zone, 25.0, {"zone_style_filter": True})
    assert removed == 1
    assert flash_off.deleted and flash_off.removed_by == "out_of_style"
    assert not long_off.deleted and "zone_outlier" in long_off.validation
    assert not trailer_flash_mid.deleted and "zone_outlier" not in trailer_flash_mid.validation

    flash_off.restore()
    assert not flash_off.deleted
    note = clean_ending({"z_dlg": subs_stable}, 25.0, {"zone_style_filter": True})
    assert "out-of-baseline flashes" in note


def test_reject_visual_non_dialogue_blocks_scene_signs_safely():
    # Caso real «行有» / «双市之战»: zone_outlier o conf<0.92 + kind='sign' + has_text < 0.50 -> rechazada.
    scene = _sub("双市之战", 30166, 30190, conf=0.874)
    scene.validation["zone_outlier"] = {"y_off": 21.0, "h_ratio": 1.73, "reasons": ["height_outlier"]}
    decs = [
        {"frame": 30166, "has_text": 0.47, "reading_probability": 0.62, "kind": "sign", "kind_probability": 0.60, "text": "双市之战"},
        {"frame": 30170, "has_text": 0.45, "reading_probability": 0.73, "kind": "sign", "kind_probability": 0.65, "text": "双市之战"},
        {"frame": 30190, "has_text": 0.41, "reading_probability": 0.74, "kind": "sign", "kind_probability": 0.70, "text": "双市之战"},
    ]
    assert reject_visual_non_dialogue(scene, decs, {"presence_threshold": 0.5, "reject_scene_noise": True}) is True
    assert scene.deleted and scene.removed_by == "scene_text"
    scene.restore()

    # High-confidence multi-frame line ("一目", conf=1.0, dur=15, not zone_outlier): not dropped on edge dips.
    yimu = _sub("一目", 10533, 10547, conf=1.0)
    decs_ym = [
        {"frame": 10533, "has_text": 0.23, "reading_probability": 0.51, "kind": "empty", "kind_probability": 0.55, "text": ""},
        {"frame": 10547, "has_text": 0.27, "reading_probability": 0.51, "kind": "empty", "kind_probability": 0.55, "text": "一目"},
    ]
    assert reject_visual_non_dialogue(yimu, decs_ym, {"presence_threshold": 0.5, "reject_scene_noise": True}) is False
    assert not yimu.deleted

    # Single-character sign ("是", has_text=0.48, kind='sign'): must not be dropped by len >= 2 rule.
    one_char_real = _sub("是", 100, 109)
    decs_1c = [
        {"frame": 100, "has_text": 0.48, "reading_probability": 0.70, "kind": "sign", "kind_probability": 0.80, "text": "是"},
        {"frame": 109, "has_text": 0.39, "reading_probability": 0.68, "kind": "sign", "kind_probability": 0.80, "text": "是"},
    ]
    assert reject_visual_non_dialogue(one_char_real, decs_1c, {"presence_threshold": 0.5}) is False
    assert not one_char_real.deleted

    # Legitimate dialogue (kind='dialogue') is preserved even when has_text is borderline.
    dlg = _sub("好吧", 200, 215)
    decs_dlg = [
        {"frame": 200, "has_text": 0.45, "reading_probability": 0.80, "kind": "dialogue", "kind_probability": 0.90, "text": "好吧"},
        {"frame": 215, "has_text": 0.46, "reading_probability": 0.82, "kind": "dialogue", "kind_probability": 0.90, "text": "好吧"},
    ]
    assert reject_visual_non_dialogue(dlg, decs_dlg, {"presence_threshold": 0.5}) is False
    assert not dlg.deleted


def test_fast_ocr_lines_clamped_pad_x_recovers_edges_without_bleed():
    import numpy as np

    ocr = FastCpuOcr.__new__(FastCpuOcr)
    assert ocr.PAD_X == 0.35 and ocr.PAD_X_WIDE == 0.58
    isolated = [[453.0, 24.0], [867.0, 24.0], [867.0, 82.0], [453.0, 82.0]]

    # Without image or with empty wings (0% ink) / solid white wall (100%): keeps PAD_X=0.35.
    img_dark = np.zeros((107, 1250, 3), dtype=np.uint8)
    img_dark[30:76, 460:860] = 240
    b_dark = ocr._lines([isolated], 1250, 107, image=img_dark)
    assert len(b_dark) == 1 and 430 <= b_dark[0][0] <= 435 and 885 <= b_dark[0][2] <= 890

    img_wall = img_dark.copy()
    img_wall[25:80, 410:435] = 250  # >45% solid white block on left wing: do not expand
    b_wall = ocr._lines([isolated], 1250, 107, image=img_wall)
    assert b_wall[0][0] >= 430

    # Thin horizontal stroke like "一" (~10% ink) on left wing: expands to PAD_X_WIDE=0.58.
    img_yi = img_dark.copy()
    img_yi[48:55, 421:434] = 245
    b_yi = ocr._lines([isolated], 1250, 107, image=img_yi)
    assert b_yi[0][0] <= 421

    # Vertically overlapping adjacent boxes: horizontal padding stops at midpoint (502).
    card = [[67.0, 5.0], [494.0, 5.0], [494.0, 57.0], [67.0, 57.0]]
    dlg = [[511.0, 21.0], [788.0, 21.0], [788.0, 68.0], [511.0, 68.0]]
    pair_boxes = ocr._lines([card, dlg], 1093, 84)
    assert len(pair_boxes) == 2
    assert pair_boxes[0][2] <= 503 and pair_boxes[1][0] >= 502


def test_merge_similar_absorbs_1frame_fade_tail_misread():
    # Sustained line "焚天煮海" (37 frames, 0.995) + 2 empty frames + "梦天煮海" (1-frame fade tail, 0.838)
    main = _sub("焚天煮海", 5176, 5212, conf=0.995)
    tail = _sub("梦天煮海", 5215, 5215, conf=0.838, validation={"gap_before_empty_frames": 2})
    out = merge_similar([main, tail], threshold=0.80, max_gap_frames=2, stage_frames=11)
    assert len(out) == 1 and out[0].text == "焚天煮海" and out[0].frame_end == 5215


def test_drop_credits_catches_fragmented_fast_scroll():
    # Fragmented fast scroll credits (30 lines of 1-4 frames over 30 s, 2 credit keywords).
    dlgs = [_sub(f"正常对话{i}", i * 100, i * 100 + 40) for i in range(5)]
    subs = [
        _sub("上海腾讯企鹅影视文化传播有限公司" if i == 5 else ("运营统筹 李杨" if i == 15 else f"人名{i}"), 1000 + i * 25, 1000 + i * 25 + 3)
        for i in range(30)
    ]
    removed = drop_credits({"z1": dlgs + subs}, 25.0, {})
    assert removed == 30
    assert all(not d.deleted for d in dlgs)
    assert all(s.deleted and s.removed_by == "credits" for s in subs)


def test_normalize_script_helper():
    assert normalize_script("冷靜凈化名冊", "simplified") == "冷静净化名册"
    assert normalize_script("冷靜凈化名冊", "none") == "冷靜凈化名冊"


def _box_x(x0: float, x1: float) -> list[list[list[float]]]:
    return [[[x0, 20.0], [x1, 20.0], [x1, 70.0], [x0, 70.0]]]


def test_recentered_distinct_dialogues_do_not_merge_while_fade_in_still_merges():
    from qiroocr.extraction.postprocess import is_layout_recentered_jump

    # Centered "元" [719..818] (cx=768.5) -> gap 3 empty frames -> centered "元始天尊" [652..881] (cx=766.5).
    b_short = _box_x(719.0, 818.0)
    b_long = _box_x(652.0, 881.0)
    assert is_layout_recentered_jump("元", b_short, "元始天尊", b_long) is True

    zone = Zone(id="z1", name="Dialogues", x=0, y=0, w=1600, h=120, style=StyleSpec(name="Dialogues"))
    frames = [
        *[_pf(f, "元", conf=1.0, box=b_short[0]) for f in range(10, 17)],
        *[_pf(f, None) for f in range(17, 20)],
        *[_pf(f, "元始天尊", conf=1.0, box=b_long[0]) for f in range(20, 45)],
    ]
    grouped = pipeline._group(frames, 65, 25.0)
    subs = [pipeline._to_extracted(zone, g) for g in grouped]
    assert [s.text for s in subs] == ["元", "元始天尊"]

    merged = merge_similar(subs, threshold=0.80, max_gap_frames=4, stage_frames=10)
    assert [s.text for s in merged] == ["元", "元始天尊"]

    cfg = AppConfig()
    assert join_stable_dialogues(merged, 25.0, cfg, lambda *a: {"confirmed": True}) == 0
    applied, suggestions = grouping.group_all(merged, 25.0, cfg)
    assert applied == 0 and suggestions == []
    assert [s.text for s in exportable(merged)] == ["元", "元始天尊"]

    # Zero-gap left-to-right fade-in of "元始天尊" where 1-frame prefix stays anchored near left edge: MUST merge.
    fade_prefix = _box_x(652.0, 710.0)
    assert is_layout_recentered_jump("元", fade_prefix, "元始天尊", b_long) is False
    fade_subs = [
        _sub("元", 10, 10, conf=0.82, boxes=fade_prefix),
        _sub("元始天尊", 11, 35, conf=0.99, boxes=b_long),
    ]
    applied_f, _ = grouping.group_all(fade_subs, 25.0, cfg)
    assert applied_f == 1
    assert [s.text for s in exportable(fade_subs)] == ["元始天尊"]


def test_sustained_added_char_and_distinct_two_char_lines_stay_separate():
    cfg = AppConfig()
    b_s = _box_x(700.0, 900.0)
    b_l = _box_x(675.0, 925.0)
    a = _sub("生灵涂炭", 10, 22, conf=0.98, boxes=b_s)
    b = _sub("生灵涂炭呐", 23, 38, conf=0.98, boxes=b_l)
    assert len(merge_similar([a, b], 0.80, 2, stage_frames=10)) == 2
    assert join_stable_dialogues([a, b], 25.0, cfg, lambda *_: {"confirmed": True}) == 0

    c = _sub("师兄", 100, 107, conf=0.98, boxes=_box_x(720.0, 820.0))
    d = _sub("师叔", 108, 116, conf=0.98, boxes=_box_x(720.0, 820.0))
    applied, suggestions = grouping.group_all([c, d], 25.0, cfg)
    assert applied == 0 and suggestions == []
    assert join_stable_dialogues([c, d], 25.0, cfg, lambda *_: {"confirmed": True}) == 0
    assert [s.text for s in exportable([c, d])] == ["师兄", "师叔"]


def test_pick_winner_prefers_clean_consensus_over_slash_artifact():
    from qiroocr.extraction.stable_dialogues import _pick_winner

    clean = _sub("松菏公園", 10, 38, conf=0.96)
    noisy = _sub("三/松菏公園", 39, 44, conf=0.92)
    assert _pick_winner(clean, noisy, same=False) is clean
    assert _pick_winner(noisy, clean, same=False) is clean


if __name__ == "__main__":
    tests = [
        test_repeated_papa_with_120ms_empty_gap_stays_two_lines,
        test_single_frame_ocr_dropout_still_merges_papa,
        test_long_utterance_with_tail_flicker_still_merges,
        test_verified_empty_gap_blocks_even_short_utterances,
        test_fast_ocr_lines_separates_offset_side_card_and_merges_same_line,
        test_zone_style_filter_adaptive_vs_multi_baseline,
        test_reject_visual_non_dialogue_blocks_scene_signs_safely,
        test_fast_ocr_lines_clamped_pad_x_recovers_edges_without_bleed,
        test_merge_similar_absorbs_1frame_fade_tail_misread,
        test_drop_credits_catches_fragmented_fast_scroll,
        test_normalize_script_helper,
        test_recentered_distinct_dialogues_do_not_merge_while_fade_in_still_merges,
        test_sustained_added_char_and_distinct_two_char_lines_stay_separate,
        test_pick_winner_prefers_clean_consensus_over_slash_artifact,
    ]
    for fn in tests:
        fn()
        print(f"OK  {fn.__name__}")
    print(f"{len(tests)}/{len(tests)} precision tests passed")
