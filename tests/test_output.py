"""Output tests: .srt, .ass with one style per zone, and duplicate merging."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.extraction.postprocess import merge_similar
from qiroocr.extraction.writer import build_style_table, write_ass, write_srt
from qiroocr.models import ExtractedSub, StyleSpec, Zone

FAILURES: list[str] = []
FPS = 25.0


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def sub(zone: Zone, start: int, end: int, text: str, conf: float = 0.95,
        source: str = "paddle") -> ExtractedSub:
    return ExtractedSub(
        zone_id=zone.id, zone_name=zone.name, style_name=zone.style.ass_name(),
        frame_start=start, frame_end=end, text=text, confidence=conf,
        best_frame=start, source=source,
    )


def test_ass_boundaries() -> None:
    print("\n[half-frame .ass boundaries]")
    from qiroocr.extraction.writer import ass_boundary
    # CFR at 30 fps without timestamp table: half frame before frame instant.
    check(abs(ass_boundary(4563, 4563 / 30, 30.0) - (4562.5 / 30)) < 1e-9, "without table: half frame before")
    # With real timestamps table (VFR): midpoint between previous frame and this one.
    times = [0.0, 0.040, 0.100, 0.130]
    check(abs(ass_boundary(2, 0.100, 25.0, times) - 0.070) < 1e-9, "with table: midpoint between frames")
    check(ass_boundary(0, 0.0, 25.0, times) == 0.0, "frame 0 is not shifted earlier")
    check(ass_boundary(4, 0.160, 25.0, times) == 0.160, "past last frame keeps video end boundary")
    # Matches Aegisub frame-snapping convention: (frame - 0.5) / fps in centiseconds.
    from qiroocr.extraction.writer import _ass_time
    check(_ass_time(ass_boundary(4563, 4563 / 30, 30.0)) == "0:02:32.08", "frame 4563 at 30 fps -> 152.08 s")
    check(_ass_time(ass_boundary(4585, 4585 / 30, 30.0)) == "0:02:32.82", "frame 4585 at 30 fps -> 152.82 s")


def test_ass_colors() -> None:
    print("\n[.ass colors and style line]")
    style = StyleSpec(name="Dialogue", primary="#FFCC00", outline_color="#101820",
                      bold=True, size=54, outline=2.5, shadow=0, alignment=8)
    line = style.ass_line()
    # ASS uses &HAABBGGRR: RGB order is reversed to BGR.
    check("&H0000CCFF" in line, "primary color converts RGB to BGR")
    check("&H00201810" in line, "outline color converts RGB to BGR")
    check(",-1," in line, "bold writes as -1")
    check(line.split(",")[2] == "54", "size goes in its field")
    check(line.endswith(",1"), "ends with Encoding")
    check(line.count(",") == 22, "has all 23 V4+ format fields")


def test_style_dedup() -> None:
    print("\n[unique style names]")
    zones = [
        Zone(name="A", x=0, y=0, w=10, h=10, style=StyleSpec(name="Dialogue")),
        Zone(name="B", x=0, y=0, w=10, h=10, style=StyleSpec(name="Dialogue")),
        Zone(name="C", x=0, y=0, w=10, h=10, style=StyleSpec(name="Dialogue")),
    ]
    table = build_style_table(zones)
    names = [table[z.id].ass_name() for z in zones]
    check(names == ["Dialogue", "Dialogue2", "Dialogue3"],
          f"duplicate names are suffixed: {names}")
    check(len(set(names)) == 3, "no duplicate style names in .ass")


def test_ass_file() -> None:
    print("\n[.ass file with two zones]")
    bottom = Zone(name="Dialogue", x=0, y=900, w=1920, h=150,
                  style=StyleSpec(name="Dialogue", alignment=2))
    top = Zone(name="Signs", x=0, y=0, w=1920, h=120,
               style=StyleSpec(name="Signs", alignment=8, primary="#00AEFF"))
    subs = [
        sub(bottom, 25, 74, "bottom line"),
        sub(top, 50, 99, "two-line\nsign"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.ass"
        write_ass(path, subs, [bottom, top], FPS, 1920, 1080, video_path="C:/v/ep.mkv")
        text = path.read_text(encoding="utf-8-sig")

    check("PlayResX: 1920" in text and "PlayResY: 1080" in text, "saves resolution")
    check("[V4+ Styles]" in text and "[Events]" in text, "contains required sections")
    check(text.count("\nStyle: ") == 2, "writes one style per zone")
    check("Style: Signs" in text, "upper zone style is present")
    check("Video File: C:/v/ep.mkv" in text, "references video for Aegisub")
    check(",Dialogue,,0,0,0,,bottom line" in text, "event uses its zone style")
    check("two-line\\Nsign" in text, "line break encodes as \\N")
    # 25 fps: frame 25 = 1.00 s, exclusive end at frame 75 = 3.00 s.
    # Half-frame midpoint convention: 1.00 - 0.02 = 0.98 s and 3.00 - 0.02 = 2.98 s.
    check("0:00:00.98,0:00:02.98" in text, "timings compute with fps and half-frame offset")
    events = [l for l in text.splitlines() if l.startswith("Dialogue:")]
    check(len(events) == 2, "one event per line")
    check(events[0].startswith("Dialogue: 0,0:00:00.98"), "events are sorted")


def test_srt_file() -> None:
    print("\n[.srt file]")
    zone = Zone(name="Z", x=0, y=0, w=10, h=10)
    subs = [sub(zone, 50, 99, "second"), sub(zone, 25, 49, "first")]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.srt"
        count = write_srt(path, subs, FPS)
        text = path.read_text(encoding="utf-8")

    check(count == 2, "returns count written")
    check(text.startswith("1\n00:00:01,000 --> 00:00:02,000\nfirst"),
          "sorts by time and numbers from 1")
    check("2\n00:00:02,000 --> 00:00:04,000\nsecond" in text, "second line is accurate")


def test_merge() -> None:
    print("\n[merging near-identical lines]")
    zone = Zone(name="Z", x=0, y=0, w=10, h=10)
    subs = [
        sub(zone, 0, 10, "两族共同创立的", conf=0.80),
        sub(zone, 11, 20, "两族共同创立", conf=0.90),      # one character fewer: same line
        sub(zone, 21, 30, "完全different", conf=0.90),
    ]
    merged = merge_similar(subs, 0.80)
    check(len(merged) == 2, f"merges similar pair and leaves distinct line ({len(merged)})")
    check(merged[0].frame_start == 0 and merged[0].frame_end == 20,
          "merged line spans from first to last")
    check(merged[0].text == "两族共同创立的", "longer reading wins")

    # Winning text keeps its origin best_frame for downstream re-reading.
    subs2 = [
        sub(zone, 0, 10, "abc", conf=0.70),
        sub(zone, 11, 17, "abcd", conf=0.95),     # 7-frame flash: >=0.4 s stays separate
    ]
    subs2[1].best_frame = 15
    merged2 = merge_similar(subs2, 0.50)
    check(len(merged2) == 1, "both merge")
    check(merged2[0].text == "abcd" and merged2[0].best_frame == 15,
          "best_frame of winning reading is preserved")

    check(merge_similar([], 0.8) == [], "empty list is handled")
    single = merge_similar([sub(zone, 0, 5, "one")], 0.8)
    check(len(single) == 1, "single line passes through unchanged")


if __name__ == "__main__":
    test_ass_boundaries()
    test_ass_colors()
    test_style_dedup()
    test_ass_file()
    test_srt_file()
    test_merge()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
