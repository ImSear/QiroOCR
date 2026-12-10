"""Stages of a single subtitle (growing or shrinking text) and scene text."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.cleanup.language import profile_for
from qiroocr.extraction.ocr_types import PredictedFrames
from qiroocr.extraction.pipeline import _group

FPS = 25
FAILURES: list[str] = []


def check(name: str, ok: bool, extra: str = "") -> None:
    print(("  OK    " if ok else "  FAIL  ") + name + (f"  ({extra})" if extra else ""))
    if not ok:
        FAILURES.append(name)
    if "pytest" in sys.modules:
        assert ok, f"{name} ({extra})" if extra else name


def box(x0, x1):
    return [[x0, 0], [x1, 0], [x1, 40], [x0, 40]]


def frame(index, words, profile=None):
    """words: [(text, x0, x1)] -> predicted frame with those boxes, all at 0.99 confidence."""
    rows = [[box(x0, x1), (text, 0.99)] for text, x0, x1 in words]
    return PredictedFrames(index, [rows], 0.75, profile)


def stage_frames(stages, start=100):
    frames, i = [], start
    for words, count in stages:
        for _ in range(count):
            frames.append(frame(i, words))
            i += 1
        # no empty frame between stages: text transitions directly
    return frames


def texts(frames):
    return [(s.index_start, s.index_end, s.text) for s in _group(frames, 65, FPS)]


def main() -> None:
    # 1) growing: "我" 15 frames -> "我不知道" 19 frames => two lines
    got = texts(stage_frames([([("我", 0, 40)], 15), ([("我不知道", 0, 160)], 19)]))
    check("grows through stable stages: two lines", [t for _, _, t in got] == ["我", "我不知道"], str(got))
    check("split lands on transition frame", got and got[0][1] == 114 and got[1][0] == 115, str(got))

    # 2) shrinking: "需要借助暗夜玫瑰的力量" 34 frames -> "借助暗夜玫瑰的力量" 39 frames
    long_a, long_b = "需要借助暗夜玫瑰的力量", "借助暗夜玫瑰的力量"
    got = texts(stage_frames([([(long_a, 0, 440)], 34), ([(long_b, 0, 360)], 39)]))
    check("shrinks through stable stages: two lines", [t for _, _, t in got] == [long_a, long_b], str(got))

    # 3) fast typewriter reveal (3-frame stages): stays a single line
    got = texts(stage_frames([([("饶", 0, 40)], 3), ([("饶命", 0, 80)], 3), ([("饶命啊", 0, 120)], 20)]))
    check("fast typewriter reveal stays one line", len(got) == 1, str(got))

    # 4) trailing stray punctuation does not split the line
    got = texts(stage_frames([([("临州守墓人集结完毕", 0, 360)], 20), ([("临州守墓人集结完毕.", 0, 380)], 20)]))
    check("trailing punctuation does not split line", len(got) == 1, str(got))

    # 5) foreign scene text ("TS" on a prop) next to real dialogue line
    cjk = profile_for("ch")
    frames = [frame(100 + i, [("我说", 0, 80), ("TS", 400, 440)], cjk) for i in range(10)] + \
             [frame(110 + i, [("TS", 400, 440)], cjk) for i in range(10)] + \
             [frame(120 + i, [("这赌场失意", 0, 200), ("TS", 400, 440)], cjk) for i in range(12)]
    got = texts(frames)
    check("scene text TS neither enters nor bridges dialogue", [t for _, _, t in got] == ["我说", "这赌场失意"], str(got))
    mixed = [frame(100 + i, [("每周三下午18点 SVIP 更新", 0, 400)], cjk) for i in range(12)]
    check("mixed box (CJK + Latin) preserved", texts(mixed)[0][2] == "每周三下午18点 SVIP 更新", str(texts(mixed)))
    inline = [frame(100 + i, [("每周三下午18点", 0, 200), ("SVIP", 210, 280), ("更新", 290, 360)], cjk) for i in range(12)]
    check("Latin token between subtitle boxes preserved",
          texts(inline)[0][2] == "每周三下午18点 SVIP 更新", str(texts(inline)))
    edge = [frame(100 + i, [("TSINB RD", 0, 90), ("咱不弄死就行呗", 100, 400)], cjk) for i in range(12)]
    check("edge foreign box stripped", texts(edge)[0][2] == "咱不弄死就行呗", str(texts(edge)))
    check("Latin zone is not filtered", frame(0, [("Hello", 0, 100)], None).text == "Hello")
    check("standalone numbers are not foreign", frame(0, [("12", 0, 40)], cjk).text == "12")

    test_later_phases()

    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)


def _sub(text, start, end, conf=0.99, zone="z"):
    from qiroocr.models import ExtractedSub
    box = [[10, 10], [30, 10], [30, 30], [10, 30]]
    return ExtractedSub(zone_id=zone, zone_name="Z", style_name="D", frame_start=start, frame_end=end,
                        text=text, confidence=conf, best_frame=start, boxes=[box])


def test_later_phases() -> None:
    """Later stages (merge and burst grouping) must also keep stable stages separate."""
    from types import SimpleNamespace

    from qiroocr.extraction import grouping
    from qiroocr.extraction.postprocess import merge_similar, stage_frames_for

    min_frames = stage_frames_for(FPS)
    cfg = SimpleNamespace(grouping={}, globals={"merge_similarity": 0.80}, cleanup={"expected_language": "auto"})
    cfg.globals["lang"] = "ch"

    # "我" 15 frames + "我不知道" 19 frames: neither merge_similar nor bursts merge them
    pair = [_sub("我", 100, 114), _sub("我不知道", 115, 133)]
    check("merge_similar keeps two stable stages", len(merge_similar(list(pair), 0.8, 2, min_frames)) == 2)
    check("burst grouping keeps stable stages separate", grouping.find_bursts(pair, FPS, cfg) == [])

    # "需要借助…" -> "借助…" (ratio 0.9 > 0.8): stays separate too
    pair = [_sub("需要借助暗夜玫瑰的力量", 100, 133), _sub("借助暗夜玫瑰的力量", 134, 172)]
    check("similar stable stages (ratio 0.9) remain separate", len(merge_similar(list(pair), 0.8, 2, min_frames)) == 2)

    # 2-3 frame partial OCR flashes still merge cleanly
    flashes = [_sub("二位", 100, 112), _sub("位", 113, 115), _sub("立", 116, 117)]
    check("short flashes still group together", len(grouping.find_bursts(flashes, FPS, cfg)) == 1)
    check("tail flash adjacent to longer line merges",
          len(merge_similar([_sub("中文", 10, 20), _sub("中文啊", 21, 27)], 0.5, 2, min_frames)) == 1)


if __name__ == "__main__":
    main()
