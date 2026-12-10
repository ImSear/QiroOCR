"""Language cleanup, burst grouping, and reversible deletion."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.cleanup import language
from qiroocr.config import AppConfig
from qiroocr.extraction import grouping
from qiroocr.extraction.writer import exportable, write_ass, write_srt
from qiroocr.models import ExtractedSub, StyleSpec, Zone

FAILURES: list[str] = []
FPS = 25.0


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def sub(text: str, start: int, end: int, conf: float = 0.9,
        zone: str = "z1", name: str = "Dialogues") -> ExtractedSub:
    return ExtractedSub(zone_id=zone, zone_name=name, style_name="D",
                        frame_start=start, frame_end=end, text=text,
                        confidence=conf, best_frame=start)


def make_cfg() -> AppConfig:
    cfg = AppConfig.load(Path(tempfile.mkdtemp()) / "config.json")
    cfg.validation["enabled"] = False
    cfg.globals["lang"] = "ch"
    return cfg


# ── Language ──────────────────────────────────────────────────────────────────
def test_language() -> None:
    print("\n[script classification per text]")
    ch = language.profile_for("ch")

    check(language.is_suspicious("V", ch), "'V' is suspicious in Chinese")
    check(language.is_suspicious("abc", ch), "'abc' is suspicious too")
    check(language.is_suspicious("Il", ch), "'Il' is suspicious too")
    check(not language.is_suspicious("二位", ch), "'二位' is valid")
    check(not language.is_suspicious("第3话", ch),
          "'第3话' is valid: digits do not count as foreign letters")
    check(not language.is_suspicious("2024", ch), "'2024' is numeric and neutral")
    check(not language.is_suspicious("。！", ch), "punctuation alone is neutral")
    check(not language.is_suspicious("", ch), "empty text is not suspicious")

    # Mixed scripts: letter ratio decides.
    check(not language.is_suspicious("陈明也没办法A", ch),
          "1 Latin letter among 6 CJK chars stays below threshold (14%)")
    check(language.is_suspicious("AB尘", ch),
          "2 Latin letters of 3 triggers check (67%)")

    print("\n[other scripts]")
    ja = language.profile_for("japan")
    ko = language.profile_for("korean")
    en = language.profile_for("en")
    check(not language.is_suspicious("こんにちは", ja), "kana belongs to Japanese")
    check(language.is_suspicious("こんにちは", ko), "kana is foreign to Korean")
    check(not language.is_suspicious("안녕하세요", ko), "hangul belongs to Korean")
    check(not language.is_suspicious("Hello world", en), "Latin belongs to English")
    check(language.is_suspicious("你好", en), "CJK is foreign to English")

    print("\n[exact ratio]")
    check(abs(language.foreign_ratio("AB", ch) - 1.0) < 1e-9, "'AB' -> 100% foreign")
    check(abs(language.foreign_ratio("二位", ch)) < 1e-9, "'二位' -> 0%")
    check(abs(language.foreign_ratio("二A", ch) - 0.5) < 1e-9, "'二A' -> 50%")


# ── Burst grouping: partial OCR sequence ─────────────────────────────────────
def user_case() -> list[ExtractedSub]:
    """Four consecutive events at 25 fps forming one partial OCR burst:

    0:05:55.52 -> 0:05:55.60   立
    0:05:55.60 -> 0:05:55.80   位
    0:05:55.84 -> 0:05:55.96   二位
    0:05:56.08 -> 0:05:56.12   V
    """
    return [
        sub("立", 8888, 8889, 0.61),
        sub("位", 8890, 8894, 0.70),
        sub("二位", 8896, 8898, 0.93),
        sub("V", 8902, 8902, 0.40),
    ]


def test_user_case() -> None:
    print("\n[burst case: 立 / 位 / 二位 / V -> 二位]")
    cfg = make_cfg()
    subs = user_case()

    bursts = grouping.find_bursts(subs, FPS, cfg)
    check(len(bursts) == 1, f"detects one burst: {len(bursts)}")
    burst = bursts[0]
    check(len(burst.members) == 4, f"with four members: {len(burst.members)}")
    check(burst.kind in (grouping.AUTO, grouping.SUGGEST),
          f"classified as groupable ({burst.kind}: {burst.reason})")

    winner = grouping.pick_representative(burst, language.profile_for("ch"))
    check(winner.text == "二位", f"picks cleanest reading: {winner.text!r}")

    grouping.apply_group(burst, winner)
    check(winner.frame_start == 8888, f"starts at first frame: {winner.frame_start}")
    check(winner.frame_end == 8902, f"ends at last frame: {winner.frame_end}")
    check(abs(winner.start_seconds(FPS) - 355.52) < 0.01,
          f"= 0:05:55.52 ({winner.start_seconds(FPS):.2f}s)")
    check(abs(winner.end_seconds(FPS) - 356.12) < 0.01,
          f"ends at 0:05:56.12 ({winner.end_seconds(FPS):.2f}s)")

    gone = [s for s in subs if s.deleted]
    check(len(gone) == 3, f"other three members discarded: {len(gone)}")
    check(all(s.removed_by == "grouped" for s in gone), "marked as grouped")
    check(len(exportable(subs)) == 1, "exports single merged line")
    check(exportable(subs)[0].text == "二位", "keeps winning text")

    # Grouping can be undone cleanly.
    grouping.ungroup(winner, subs)
    check(not any(s.deleted for s in subs), "undo restores all four lines")
    check(winner.frame_start == 8896 and winner.frame_end == 8898,
          "restores original frame range on winner")
    check(len(exportable(subs)) == 4, "all four lines exported again")


def test_grouping_rules() -> None:
    print("\n[when bursts group vs stay separate]")
    cfg = make_cfg()

    # Substring containment: unambiguous automatic group.
    contained = [sub("位", 100, 102), sub("二位", 104, 108)]
    bursts = grouping.find_bursts(contained, FPS, cfg)
    check(len(bursts) == 1 and bursts[0].kind == grouping.AUTO,
          "'位' inside '二位' -> automatic")

    # Separated in time: distinct occurrences despite matching text.
    apart = [sub("二位", 100, 110), sub("二位", 400, 410)]
    check(grouping.find_bursts(apart, FPS, cfg) == [],
          "identical lines 12 s apart stay separate")

    # Different zones: never mixed.
    two_zones = [sub("上", 100, 102, zone="z1"), sub("上下", 103, 106, zone="z2")]
    check(grouping.find_bursts(two_zones, FPS, cfg) == [],
          "lines from different zones do not group")

    # Consecutive distinct dialogues: not grouped.
    distinct = [sub("你好世界啊", 100, 120), sub("再见朋友们", 122, 140)]
    bursts = grouping.find_bursts(distinct, FPS, cfg)
    check(bursts == [], "two long distinct lines do not group")

    # Overlong burst: discarded.
    cfg.grouping["max_burst_s"] = 0.5
    long_burst = [sub("位", 100, 105), sub("二位", 106, 130)]
    check(grouping.find_bursts(long_burst, FPS, cfg) == [],
          "burst exceeding max_burst_s is rejected")


def test_group_all() -> None:
    print("\n[full grouping pass]")
    cfg = make_cfg()
    subs = user_case() + [sub("你好世界", 9200, 9260)]
    applied, suggestions = grouping.group_all(subs, FPS, cfg)

    # First burst is suggestive rather than automatic: 立 is not contained in 二位,
    # so conservative grouping routes it to Suggestions instead of auto-merging.
    check(applied == 0, f"uncertain burst is not auto-applied ({applied} applied)")
    check(len(suggestions) == 1, f"surfaced as suggestion: {len(suggestions)}")
    check(suggestions[0].kind == grouping.SUGGEST, "marked as suggest")
    check(len(exportable(subs)) == 5, "nothing discarded before confirmation")
    check(any(s.text == "你好世界" for s in exportable(subs)),
          "normal dialogue left untouched")

    # Clear containment burst merges automatically.
    obvious = [sub("位", 100, 102), sub("二位", 104, 108), sub("你好世界", 400, 460)]
    applied2, _ = grouping.group_all(obvious, FPS, cfg)
    check(applied2 == 1, "clear burst auto-merges")
    check([s.text for s in exportable(obvious)] == ["二位", "你好世界"],
          "preserves full text")

    cfg.grouping["enabled"] = False
    subs2 = user_case()
    applied2, sugg2 = grouping.group_all(subs2, FPS, cfg)
    check((applied2, sugg2) == (0, []), "disabled grouping is a no-op")
    check(len(exportable(subs2)) == 4, "preserves all lines")


# ── Reversible deletion ──────────────────────────────────────────────────────
def test_soft_delete() -> None:
    print("\n[reversible deletion]")
    subs = [sub("one", 0, 10), sub("two", 20, 30), sub("three", 40, 50)]
    subs[1].discard("language")

    check(len(exportable(subs)) == 2, "discarded line omitted from export")
    check([s.text for s in exportable(subs)] == ["one", "three"], "live lines remain")

    with tempfile.TemporaryDirectory() as tmp:
        srt = Path(tmp) / "x.srt"
        write_srt(srt, subs, FPS)
        body = srt.read_text(encoding="utf-8")
        check("two" not in body, ".srt omits discarded line")
        check("one" in body and "three" in body, ".srt keeps live lines")
        check(body.strip().startswith("1\n"), "SRT renumbers sequentially")

        zone = Zone(id="z1", name="Dialogues", style=StyleSpec(name="Dialogues"))
        ass = Path(tmp) / "x.ass"
        write_ass(ass, subs, [zone], FPS, 1920, 1080)
        events = [l for l in ass.read_text(encoding="utf-8-sig").splitlines()
                  if l.startswith("Dialogue:")]
        check(len(events) == 2, f".ass also omits discarded line: {len(events)} events")

        subs[1].restore()
        write_srt(srt, subs, FPS)
        check("two" in srt.read_text(encoding="utf-8"), "restore brings line back to .srt")

    empty = [sub("", 0, 5), sub("  ", 10, 15), sub("ok", 20, 25)]
    check(len(exportable(empty)) == 1, "blank lines omitted from export")


if __name__ == "__main__":
    test_language()
    test_user_case()
    test_grouping_rules()
    test_group_all()
    test_soft_delete()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
