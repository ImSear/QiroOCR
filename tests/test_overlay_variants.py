"""Fixed overlay row inside the dialogue zone (copyright banner) and T/S flicker handling.

Cases covered:
- Copyright notice above each dialogue line causing unintended merges and notice bleed.
- Alternating Traditional/Simplified readings ("沒完沒了" / "没完沒了").
- Stage transition ("陈明哥哥" / "陳明哥哥" 0.8 s followed by "陈明" 2 s).
- Variant split ("凈水长流" + "净水长流").
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.extraction.ocr_types import PredictedFrames
from qiroocr.extraction.pipeline import _drop_overlay_rows, _group
from qiroocr.extraction.postprocess import fold, merge_similar, stage_frames_for
from qiroocr.models import ExtractedSub

FPS = 25
FAILURES: list[str] = []
NOTICE = "改编自示例 文学平台 改编自示例集团旗下同名小说《示例之书》"


def check(name: str, ok: bool, extra: str = "") -> None:
    print(("  OK    " if ok else "  FAIL  ") + name + (f"  ({extra})" if extra else ""))
    if not ok:
        FAILURES.append(name)
    if "pytest" in sys.modules:
        assert ok, f"{name} ({extra})" if extra else name


def frame(index, rows, end=None):
    """rows: [(text, x0, x1, y0)] -> predicted frame with height-40 boxes at 0.99 confidence."""
    data = [[[[x0, y0], [x1, y0], [x1, y0 + 40], [x0, y0 + 40]], (text, 0.99)] for text, x0, x1, y0 in rows]
    f = PredictedFrames(index, [data], 0.75)
    f.end_index = index if end is None else end
    return f


def texts(frames):
    return [s.text for s in _group(_drop_overlay_rows(frames, FPS), 65, FPS)]


def notice_frames(dialogues, step=50, notice=NOTICE, gap=5):
    """2 s dialogue blocks with fixed banner above, separated by banner-only gaps."""
    frames, i = [], 100
    for text in dialogues:
        frames.append(frame(i, [(notice, 100, 900, 0), (text, 300, 300 + 40 * len(text), 60)], i + step - 1))
        i += step
        frames.append(frame(i, [(notice, 100, 900, 0)], i + gap - 1))
        i += gap
    return frames


def test_overlay_variants() -> None:
    FAILURES.clear()
    check("fold: traditional -> simplified", fold("沒完沒了 凈 陳明") == "没完没了 净 陈明")
    check("fold: simplified unchanged", fold("没完没了") == "没完没了")

    # 1) Fixed banner + 4 dialogues (~22 s): only the 4 dialogues remain
    dialogues = ["远古大帝", "万年前", "这片大陆上最后一位大帝", "在他消失之后"]
    got = texts(notice_frames(dialogues))
    check("fixed banner with 4 dialogues strips banner cleanly", got == dialogues, str(got))
    variant = notice_frames(dialogues)
    variant[2].lines[0][0].text = NOTICE.replace("改编自示例", "改编目示例", 1)   # single-char OCR typo (目/自)
    variant[2].text = variant[2].text.replace("改编自示例", "改编目示例", 1)
    got = texts(variant)
    check("banner reading with 1 char typo is also stripped", got == dialogues, str(got))

    # 2) Two dialogues with banner: not enough evidence to classify as fixed overlay
    got = texts(notice_frames(dialogues[:2]))
    check("only two distinct dialogues: banner left untouched", all(NOTICE.replace(" ", "")[:5] in t.replace(" ", "") for t in got), str(got))

    # 3) Two-line dialogue changing together: kept intact
    frames, i = [], 100
    for a, b in [("第一行的文字很长", "第二行"), ("另外一句台词", "也有两行"), ("第三句台词在这里", "第三句")]:
        frames.append(frame(i, [(a, 100, 500, 0), (b, 100, 300, 60)], i + 99))
        i += 100
    got = texts(frames)
    check("two-line dialogues preserved", got == ["第一行的文字很长\n第二行", "另外一句台词\n也有两行", "第三句台词在这里\n第三句"], str(got))

    # 4) Short repeated row (<8 s) with three partners: not a fixed banner
    got = texts(notice_frames(["一", "二", "三"], step=40, gap=2))
    check("short duration (<8 s) does not count as fixed banner", all(len(t.split("\n")) == 2 for t in got), str(got))

    # 5) Traditional/Simplified flicker: single event
    frames = [frame(100 + i, [("沒完沒了" if i % 3 else "没完沒了", 300, 460, 60)]) for i in range(34)]
    got = texts(frames)
    check("alternating T/S stays single event", len(got) == 1, str(got))

    # 6) Stage "陈明哥哥" (with T/S flicker) then "陈明": stays two lines
    frames = [frame(100 + i, [("陳明哥哥" if i in (3, 4, 9, 10) else "陈明哥哥", 300, 460, 60)]) for i in range(19)]
    frames += [frame(119 + i, [("陈明", 340, 420, 60)]) for i in range(49)]
    got = texts(frames)
    check("flickering stage keeps 陈明哥哥 and 陈明 separate", got == ["陈明哥哥", "陈明"], str(got))

    # 7) merge_similar: script-only variants merge and pick higher-confidence reading
    def sub(text, start, end, conf):
        return ExtractedSub(zone_id="z", zone_name="Z", style_name="D", frame_start=start, frame_end=end,
                            text=text, confidence=conf, best_frame=start)
    got = merge_similar([sub("凈水长流", 100, 114, .93), sub("净水长流", 115, 126, .99)], 0.8, 2, stage_frames_for(FPS))
    check("凈水长流 + 净水长流 merges cleanly", len(got) == 1 and got[0].frame_end == 126, str([(s.text, s.frame_end) for s in got]))
    check("higher-confidence reading wins", got and got[0].text == "净水长流", got and got[0].text)
    got = merge_similar([sub("从前现在 多点幽默", 100, 150, .99), sub("从前现在多点幽默", 151, 200, .995)], 0.8, 2, stage_frames_for(FPS))
    check("same reading with/without space prefers spaced text", len(got) == 1 and got[0].text == "从前现在 多点幽默",
          got and got[0].text)

    test_off_axis()


def main() -> None:
    test_overlay_variants()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)


def centred(index, text, end=None, axis=640, y=60):
    width = 40 * len(text)
    return frame(index, [(text, axis - width // 2, axis + width // 2, y)], end)


def test_off_axis() -> None:
    """Song credits (混 音) far to the right of the dialogue center axis inside the same zone."""
    from qiroocr.extraction.pipeline import _drop_off_axis

    base = [centred(i * 30, "第%d句台词在这里" % i, i * 30 + 24) for i in range(20)]      # 20 centered lines, 500 frames
    credits = [frame(600, [("您最推荐加入哪个帮派啊", 420, 860, 60), ("混 音", 1108, 1218, 20)], 624),
               frame(625, [("混", 1108, 1153, 20)], 640),
               frame(641, [("当然是", 580, 700, 60), ("混音", 1102, 1224, 60)], 660)]
    got = [s.text for s in _group(_drop_off_axis(base + credits, FPS), 65, FPS)][-2:]
    check("off-axis credits removed, dialogue kept", got == ["您最推荐加入哪个帮派啊", "当然是"], str(got))

    # Partial reading of a long line (right half only) between full readings: kept.
    line = "而能开启洞府的钥匙便是远古大帝玉"
    partial = [centred(600, line, 610), frame(611, [("钥匙便是远古大帝玉", 700, 1060, 60)], 613), centred(614, line, 640)]
    got = [s.text for s in _group(_drop_off_axis(base + partial, FPS), 65, FPS)][-1:]
    check("partial reading of long line untouched", got == [line], str(got))
    kept = _drop_off_axis(base + partial, FPS)[-2]
    check("partial frame itself kept", kept.text == "钥匙便是远古大帝玉", kept.text)

    # Dialogue shifts center axis later in the episode (axis 845 -> 960); short line stays valid locally.
    moved = [centred(2000, "那里", 2011, axis=760)] + [centred(2020 + i * 30, "似乎有着新的位面%d" % i, 2044 + i * 30, axis=760)
                                                       for i in range(4)]
    got = [s.text for s in _group(_drop_off_axis(base + moved, FPS), 65, FPS)][-5:]
    check("shifted-axis short line kept", got[0] == "那里", str(got))

    # Uncentered zone (left/right alternating karaoke lyrics): untouched.
    lyrics = [frame(i * 30, [("左边的歌词第%d句" % i, 100, 420, 60)] if i % 2 else [("右边的歌词第%d句" % i, 860, 1180, 60)], i * 30 + 24)
              for i in range(20)]
    check("non-centered zone not filtered", _drop_off_axis(lyrics, FPS) == lyrics)
    check("too few samples leaves input untouched", _drop_off_axis(base[:5] + credits, FPS) == base[:5] + credits)


if __name__ == "__main__":
    main()
