"""A karaoke fade residue is dropped; a short reply repeating part of the previous line is kept.

Cases covered: short recentered reply (元始哥哥你沒事吧 -> 沒事, newly centered line) vs
stationary fade/reveal fragment (命 -> 命运, letters staying in place while fading in/out).
"""
from qiroocr.extraction.credits import drop_fade_residue
from qiroocr.models import ExtractedSub


def sub(text, start, end, box):
    x0, y0, x1, y1 = box
    return ExtractedSub(zone_id="z", zone_name="z", style_name="D", frame_start=start, frame_end=end, text=text,
                        confidence=.9, best_frame=start, paddle_text=text,
                        boxes=[[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])


def run(*subs):
    drop_fade_residue({"z": list(subs)}, 25.0, {})
    return [s.deleted for s in subs]


def test_recentered_reply_is_not_residue():
    # 元始哥哥你沒事吧 spans x 505-872; 沒事 is centered at the same screen center (688), not in place.
    largo = sub("元始哥哥你沒事吧", 10057, 10088, (505, 35, 872, 81))
    corto = sub("沒事", 10089, 10105, (640, 32, 737, 86))
    assert run(largo, corto) == [False, False]


def test_stationary_fragment_is_dropped():
    # 沒事 sits in the exact slot it occupied inside the phrase (chars 5-6 of 8): residue.
    largo = sub("元始哥哥你沒事吧", 10057, 10088, (505, 35, 872, 81))
    resto = sub("沒事", 10089, 10097, (735, 35, 827, 81))
    assert run(largo, resto) == [False, True]


def test_recentered_prefix_one_char_is_not_residue():
    # 陈明哥哥 -> 陈明, newly centered line (only 1 character offset from center).
    largo = sub("陈明哥哥", 39121, 39143, (546, 31, 729, 84))
    corto = sub("陈明", 39144, 39153, (588, 32, 687, 86))
    assert run(largo, corto) == [False, False]


def test_vertical_karaoke_in_place_is_dropped():
    resto = sub("命", 100, 102, (75, 44, 125, 89))
    largo = sub("命运标锁傅", 103, 140, (70, 46, 130, 331))
    assert run(resto, largo) == [True, False]


def test_without_boxes_preserves_previous_rule():
    largo = ExtractedSub(zone_id="z", zone_name="z", style_name="D", frame_start=1, frame_end=40, text="元始哥哥你沒事吧",
                         confidence=.9, best_frame=1)
    corto = ExtractedSub(zone_id="z", zone_name="z", style_name="D", frame_start=41, frame_end=50, text="沒事",
                         confidence=.9, best_frame=41)
    assert run(largo, corto) == [False, True]


def test_multiline_neighbor_preserves_previous_rule():
    largo = sub("元始，\n博行动。", 1, 40, (657, 0, 796, 108))
    corto = sub("行动。", 41, 50, (742, 65, 796, 108))
    assert run(largo, corto) == [False, True]
