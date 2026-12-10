"""Aegisub style catalogs and choosing between readings (Lens / PaddleOCR)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from qiroocr import ass_styles
from qiroocr.models import ExtractedSub, StyleSpec, Zone
from qiroocr.results_panel import ResultsPanel

FAILURES: list[str] = []

# Real style line taken from an Aegisub catalog.
REAL = ("Style: karaoke-furigana,Microsoft YaHei,60,&H00FFFFFF,&H0000FFFF,&H00000000,"
        "&H00000000,0,0,0,0,100,100,3.4,0,1,1,1,2,20,20,106,1")


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def test_parse() -> None:
    print("\n[parsing an Aegisub Style: line]")
    s = ass_styles.parse_style_line(REAL)
    check(s is not None, "parses line")
    check(s.name == "karaoke-furigana", f"name: {s.name}")
    check(s.font == "Microsoft YaHei", f"font: {s.font}")
    check(s.size == 60, "size")
    check(s.primary == "#FFFFFF", f"primary color: {s.primary}")
    check(s.secondary == "#FFFF00", f"secondary &H0000FFFF -> #FFFF00: {s.secondary}")
    check(s.outline_color == "#000000", "outline color")
    check(abs(s.spacing - 3.4) < 1e-9, f"spacing 3.4 preserved: {s.spacing}")
    check(s.alignment == 2, "alignment")
    check((s.margin_l, s.margin_r, s.margin_v) == (20, 20, 106), "margins")

    check(ass_styles.parse_style_line("Format: Name, Fontname") is None,
          "ignores non-style lines")
    check(ass_styles.parse_style_line("") is None, "ignores blank lines")
    check(ass_styles.parse_style_line("Style: partial,Arial") is not None,
          "incomplete line fills defaults cleanly")


def test_roundtrip() -> None:
    print("\n[lossless style roundtrip]")
    s = ass_styles.parse_style_line(REAL)
    regenerated = s.ass_line()
    check(regenerated == REAL, "line reconstructs identically")
    if regenerated != REAL:
        print(f"     expected: {REAL}")
        print(f"     got:      {regenerated}")

    # Survives config serialization (dict -> StyleSpec).
    again = StyleSpec.from_dict(s.to_dict())
    check(again.ass_line() == REAL, "survives config.json serialization")


def test_catalog_files() -> None:
    print("\n[style catalog files]")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        a = StyleSpec(name="Dialogues", font="Arial", size=64, alignment=2)
        b = ass_styles.parse_style_line(REAL)
        target = folder / "sample.sty"
        ass_styles.write_catalog(target, [a, b])

        check(target.exists(), "writes .sty file")
        raw = target.read_bytes()
        check(raw.startswith(b"\xef\xbb\xbf"), "writes UTF-8 BOM like Aegisub")

        back = ass_styles.read_catalog(target)
        check(len(back) == 2, "reads both styles back")
        check(back[0].name == "Dialogues" and back[1].name == "karaoke-furigana",
              "preserves order")
        check(back[1].ass_line() == REAL, "imported style stays intact")

        listed = ass_styles.list_catalogs(folder)
        check([p.name for p in listed] == ["sample.sty"], "listed in list_catalogs")

    check(ass_styles.list_catalogs(Path(tmp)) == [],
          "non-existent folder returns empty list cleanly")


def test_real_catalog() -> None:
    print("\n[host Aegisub catalogs if present]")
    folder = ass_styles.catalog_dir()
    catalogs = ass_styles.list_catalogs()
    if not catalogs:
        print(f"  (skipped: no catalogs in {folder})")
        return
    print(f"  {len(catalogs)} catalogs in {folder}")
    total = 0
    perfect = 0
    for path in catalogs:
        for style in ass_styles.read_catalog(path):
            total += 1
            if style.ass_line().startswith("Style: "):
                perfect += 1
    check(total > 0, f"parsed {total} styles from host catalogs")
    check(perfect == total, "all re-serialize as .ass Style: lines")


def test_choice() -> None:
    print("\n[choosing between Lens and PaddleOCR readings]")
    sub = ExtractedSub(zone_id="z", zone_name="Z", style_name="S", frame_start=0,
                       frame_end=10, text="和大干世界", confidence=0.97, best_frame=5)
    check(sub.paddle_text == "和大干世界", "stores original PaddleOCR reading")
    check(sub.has_choice() is False, "no choice without Lens")

    sub.lens_text = "和大千世界"
    check(sub.has_choice(), "differing readings expose choice")
    check(sub.use_source("lens") is True, "switching to Lens updates text")
    check(sub.text == "和大千世界" and sub.source == "lens", "Lens reading becomes active")
    check(sub.other_source() == "paddle", "alternate source is PaddleOCR")

    check(sub.use_source("paddle") is True, "can switch back to PaddleOCR")
    check(sub.text == "和大干世界", "restores PaddleOCR text")

    sub.set_manual("和大千世界啊")
    check(sub.source == "manual" and sub.edited, "manual edit sets edited flag")
    check(set(sub.alternatives()) == {"paddle", "lens", "manual"},
          "retains all three alternatives")
    sub.use_source("lens")
    check(sub.text == "和大千世界" and not sub.edited,
          "choosing an engine clears edited flag")

    # Identical Lens and Paddle readings offer no toggle.
    same = ExtractedSub(zone_id="z", zone_name="Z", style_name="S", frame_start=0,
                        frame_end=1, text="same", confidence=0.9, best_frame=0)
    same.lens_text = "same"
    check(same.has_choice() is False, "identical readings offer no toggle")
    check(same.other_source() is None, "no alternate source to switch to")


def make_subs() -> list[ExtractedSub]:
    a = ExtractedSub(zone_id="1", zone_name="Dialogues", style_name="D", frame_start=100,
                     frame_end=140, text="one", confidence=0.95, best_frame=110)
    b = ExtractedSub(zone_id="1", zone_name="Dialogues", style_name="D", frame_start=200,
                     frame_end=240, text="two bad", confidence=0.62, best_frame=210)
    b.lens_text = "two good"
    b.use_source("lens")
    c = ExtractedSub(zone_id="2", zone_name="Signs", style_name="C", frame_start=300,
                     frame_end=340, text="three", confidence=0.88, best_frame=310)
    return [a, b, c]


def test_panel() -> None:
    print("\n[results table]")
    panel = ResultsPanel()
    subs = make_subs()
    panel.set_results(subs, 25.0, 85.0)

    check(panel.table.rowCount() == 3, "shows all three rows")
    check(panel._bulk.isVisibleTo(panel), "bulk source buttons appear")
    check(panel._zone_filter.isVisibleTo(panel), "zone filter appears with two zones")

    # Selecting a row requests jumping to its first frame.
    jumps: list[int] = []
    panel.seek_requested.connect(jumps.append)
    panel.table.selectRow(2)
    check(jumps == [300], f"selecting row 3 seeks frame 300: {jumps}")
    panel.table.selectRow(0)
    check(jumps[-1] == 100, "selecting row 1 seeks frame 100")

    # Clicking Source toggles between readings.
    edits: list[int] = []
    panel.edited.connect(lambda: edits.append(1))
    source_cell = panel.table.item(1, 6)
    check("⇄" in source_cell.text(), f"cell shows toggle indicator: {source_cell.text()!r}")
    panel._on_item_clicked(source_cell)
    check(subs[1].text == "two bad", "click switches to PaddleOCR reading")
    check(panel.table.item(1, 4).text() == "two bad", "table updates text")
    check(len(edits) == 1, "emits edited notification")

    panel._on_item_clicked(panel.table.item(1, 6))
    check(subs[1].text == "two good", "second click restores Lens reading")

    # Bulk switching.
    panel._apply_all("paddle")
    check(subs[1].text == "two bad", "apply all switches ambiguous lines")
    check(subs[0].text == "one" and subs[2].text == "three",
          "leaves single-source lines intact")

    # Zone filter.
    panel._zone_filter.setCurrentIndex(2)      # Signs
    check(panel.table.rowCount() == 1, "filter leaves selected zone only")
    check(panel.table.item(0, 1).text() == "Signs", "shows expected zone")
    panel._zone_filter.setCurrentIndex(0)
    check(panel.table.rowCount() == 3, "resetting to All shows all rows")


def test_panel_edit() -> None:
    print("\n[manual cell edits]")
    panel = ResultsPanel()
    subs = make_subs()
    panel.set_results(subs, 25.0, 85.0)

    item = panel.table.item(0, 4)
    item.setText("one edited")
    check(subs[0].text == "one edited", "edited text propagates to model")
    check(subs[0].source == "manual" and subs[0].edited, "marked as manual")
    check(subs[0].paddle_text == "one", "retains original reading")

    # Typing an exact known reading selects that engine source.
    panel.table.item(1, 4).setText("two bad")
    check(subs[1].source == "paddle", "typing exact PaddleOCR reading switches source to paddle")


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_parse()
    test_roundtrip()
    test_catalog_files()
    test_real_catalog()
    test_choice()
    test_panel()
    test_panel_edit()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
