"""A subtitle split into two adjacent events by one misread character merges into one.

Covers single-character variant normalization (e.g. 吾甚明自/吾甚明白 and 魂牵吶/魂牵呐).
"""
from qiroocr.extraction.postprocess import merge_similar
from qiroocr.models import ExtractedSub


def sub(text, start, end, conf, frame=None, **kw):
    return ExtractedSub(zone_id="z", zone_name="z", style_name="Dialogues", frame_start=start, frame_end=end,
                        text=text, confidence=conf, best_frame=frame if frame is not None else start,
                        paddle_text=text, **kw)


def test_one_char_variant_merges_and_keeps_confident_reading():
    out = merge_similar([sub("魂牵吶", 14765, 14779, .874), sub("魂牵呐", 14780, 14794, .957)], .80, 2)
    assert len(out) == 1
    assert (out[0].frame_start, out[0].frame_end, out[0].text) == (14765, 14794, "魂牵呐")
    assert out[0].best_frame == 14780 and out[0].confidence == .957
    assert out[0].original["text"] == "魂牵吶"          # reversible: original reading kept
    assert len(out[0].validation["merge_members"]) == 1


def test_higher_confidence_reading_wins_first_or_second():
    out = merge_similar([sub("吾甚明自", 15552, 15566, .93), sub("吾甚明白", 15567, 15575, .99)], .80, 2)
    assert [(s.text, s.frame_start, s.frame_end) for s in out] == [("吾甚明白", 15552, 15575)]
    out = merge_similar([sub("吾甚明白", 1, 10, .94), sub("吾甚明自", 11, 20, .80)], .80, 2)
    assert [(s.text, s.frame_start, s.frame_end) for s in out] == [("吾甚明白", 1, 20)]


def test_distinct_high_confidence_lines_do_not_merge():
    out = merge_similar([sub("我不知道", 1, 30, .99), sub("我也知道", 31, 60, .98)], .80, 2)
    assert len(out) == 2


def test_two_character_lines_do_not_merge():
    assert len(merge_similar([sub("是的", 1, 30, .80), sub("是吗", 31, 60, .80)], .80, 2)) == 2


def test_larger_gap_does_not_merge():
    assert len(merge_similar([sub("魂牵吶", 1, 15, .87), sub("魂牵呐", 20, 30, .95)], .80, 2)) == 2


def test_two_different_characters_do_not_merge():
    assert len(merge_similar([sub("魂牵呐啊", 1, 15, .87), sub("魂年吗啊", 16, 30, .90)], .80, 2)) == 2


def test_traditional_simplified_variant_does_not_count_as_diff():
    # 吶/呐 is the same character across scripts: only one real difference remains (牵/年).
    assert len(merge_similar([sub("魂牵吶啊", 1, 15, .87), sub("魂年呐啊", 16, 30, .90)], .80, 2)) == 1


def test_equal_length_similar_preserves_legacy_behavior():
    # Ratio 0.86 > 0.80: standard path keeps the first reading even if the second is more confident.
    out = merge_similar([sub("这是一个很长的句子", 1, 15, .90), sub("这是一个很长的句干", 16, 30, .99)], .80, 2)
    assert len(out) == 1 and out[0].text == "这是一个很长的句子"
