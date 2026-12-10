"""Results UI: reversible deleted lines, suggestions dialog, and subtitle overlay."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from qiroocr.config import AppConfig
from qiroocr.extraction import grouping
from qiroocr.group_dialog import GroupDialog
from qiroocr.main_window import MainWindow
from qiroocr.models import ExtractedSub, Preset, StyleSpec, Zone
from qiroocr.results_panel import ResultsPanel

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


def test_results_deleted() -> None:
    print("\n[results table shows and restores deleted lines]")
    panel = ResultsPanel()
    subs = [sub("one", 0, 10), sub("V", 20, 21, 0.3), sub("three", 40, 50)]
    subs[1].discard("language")
    panel.set_results(subs, FPS, 85.0)

    check(panel.table.rowCount() == 2, "only live lines shown by default")
    check("(1)" in panel._show_deleted.text(),
          f"checkbox shows count: {panel._show_deleted.text()!r}")
    check(len(panel._show_deleted.text()) <= 18,
          "checkbox label is compact enough for toolbar")
    check("1 removed" in panel._count.text(),
          f"summary counter shows removed count: {panel._count.text()!r}")

    panel._show_deleted.setChecked(True)
    check(panel.table.rowCount() == 1, "toggling shows only deleted lines")
    check(panel.table.item(0, 4).text() == "V", "shows expected deleted row")
    check(panel.table.item(0, 4).font().strikeOut(), "rendered with strikeout")
    editable = Qt.ItemFlag.ItemIsEditable in panel.table.item(0, 4).flags()
    check(not editable, "deleted rows are read-only")
    check(panel._restore_btn.isVisibleTo(panel), "Restore button becomes visible")

    notices: list[int] = []
    panel.edited.connect(lambda: notices.append(1))
    panel._restore_visible()
    check(not subs[1].deleted, "restore clears deleted flag")
    check(notices == [1], "emits edited signal after restore")
    panel._show_deleted.setChecked(False)
    check(panel.table.rowCount() == 3, "all three rows visible again")


def test_results_flagged() -> None:
    print("\n[flagged lines]")
    panel = ResultsPanel()
    s = sub("ABC", 0, 10, 0.95)
    s.flagged = "Language mismatch"
    panel.set_results([s], FPS, 85.0)
    check(panel.table.rowCount() == 1, "shown among live lines")
    tip = panel.table.item(0, 4).toolTip()
    check("expected" in tip.lower(), f"tooltip explains flag reason: {tip[:40]!r}")


def test_suggestions_button() -> None:
    print("\n[suggestions button]")
    panel = ResultsPanel()
    panel.set_results([sub("one", 0, 10)], FPS, 85.0)
    check(not panel._suggest_btn.isVisibleTo(panel), "hidden when no bursts")
    panel.set_suggestions(3)
    check(panel._suggest_btn.isVisibleTo(panel), "visible when suggestions exist")
    check("(3)" in panel._suggest_btn.text(), f"includes count: {panel._suggest_btn.text()!r}")

    requested: list[int] = []
    panel.suggestions_requested.connect(lambda: requested.append(1))
    panel._suggest_btn.click()
    check(requested == [1], "clicking emits suggestions_requested")


def test_group_dialog() -> None:
    print("\n[suggestions dialog]")
    cfg = AppConfig.load(Path(tempfile.mkdtemp()) / "config.json")
    cfg.globals["lang"] = "ch"
    subs = [sub("立", 8888, 8889, 0.61), sub("位", 8890, 8894, 0.70),
            sub("二位", 8896, 8898, 0.93), sub("V", 8902, 8902, 0.40)]
    bursts = grouping.find_bursts(subs, FPS, cfg)
    check(len(bursts) == 1, "one burst should be flagged for review")

    dialog = GroupDialog(bursts, FPS, cfg)
    check(dialog._list.count() == 1, "burst appears in the list")
    check(dialog._members.rowCount() == 4, "all four fragments are shown")
    check(dialog._text.text() == "二位",
          f"suggested reading is correct: {dialog._text.text()!r}")

    focos: list = []
    dialog.burst_focused.connect(focos.append)
    dialog._on_row(0)
    check(len(focos) == 1, "selecting a burst notifies frame preview")

    dialog._apply_current()
    check(dialog.applied_count() == 1, "burst is applied")
    check(subs[2].text == "二位" and not subs[2].deleted, "best candidate survives")
    check(subs[2].frame_start == 8888 and subs[2].frame_end == 8902,
          "timing spans the full burst")
    check(sum(1 for s in subs if s.deleted) == 3, "other three fragments are discarded")
    check(dialog._list.count() == 0, "list becomes empty")

    # Skipping leaves the burst untouched.
    subs2 = [sub("上", 100, 102), sub("下", 103, 105), sub("上下", 107, 110)]
    b2 = grouping.find_bursts(subs2, FPS, cfg)
    d2 = GroupDialog(b2, FPS, cfg)
    d2._skip()
    check(d2.applied_count() == 0, "skip does not group anything")
    check(not any(s.deleted for s in subs2), "lines remain untouched")


def test_main_window_overlay() -> None:
    print("\n[main window composes overlay across all zones]")
    tmp = Path(tempfile.mkdtemp())
    window = MainWindow(config_path=tmp / "config.json")
    window.resize(1200, 800)

    preset = window.cfg.add_preset("Test", 1920, 1080)
    z1 = Zone(id="z1", name="Dialogue", x=100, y=900, w=1700, h=150,
              style=StyleSpec(name="Dialogue", size=60, alignment=2, margin_v=40))
    z2 = Zone(id="z2", name="Signs", x=300, y=40, w=1300, h=120,
              style=StyleSpec(name="Signs", size=48, alignment=8, margin_v=30))
    preset.zones = [z1, z2]
    window.cfg.save()
    window._reload_presets(preset.id)

    frame = np.zeros((1080, 1920, 3), np.uint8)
    window.frame_view.set_frame(frame)

    class FakeInfo:
        fps = FPS
        width, height = 1920, 1080

    class FakeResult:
        info = FakeInfo()
        suggestions: list = []
        grouped = 0
        cleanup_report = None

        def __init__(self, subs):
            self.by_zone = {"z1": subs}
            self._subs = subs

        @property
        def subs(self):
            return self._subs

    subs = [sub("立", 8888, 8889, 0.61), sub("位", 8890, 8894, 0.70),
            sub("二位", 8896, 8898, 0.93)]
    window._result = FakeResult(subs)
    window._refresh_results()

    window._toggle_overlay(True)
    check(window.frame_view.overlay_visible(), "overlay turns on")
    check(window.cfg.overlay["visible"] is True, "visibility persists in config")

    window.results.table.selectRow(0)
    items = window.frame_view._overlay
    check(bool(items), "selecting a row composes the overlay")
    check(items[0].ghost is False, "first item is editable")
    check(any(i.ghost for i in items),
          f"burst siblings appear as ghosts ({len(items)} items)")
    check(all(i.label for i in items if i.ghost), "ghost items carry timestamps")

    # Moving adjusts all zones when apply_to_all_zones is True.
    window._on_overlay_moved(30, 10, 120)
    check(z1.style.margin_v == 120, f"dialogue zone updated: {z1.style.margin_v}")
    check(z2.style.margin_v == 120, f"signs zone updated: {z2.style.margin_v}")
    window._on_overlay_scaled(72)
    check(z1.style.size == 72 and z2.style.size == 72, "font size applied to both zones")
    check(z1.style.alignment == 2 and z2.style.alignment == 8,
          "each zone keeps its own alignment")

    # Restricted to a single zone.
    window.cfg.overlay["apply_to_all_zones"] = False
    window._on_overlay_scaled(90)
    check(z1.style.size == 90, "updates only active line zone when unchecked")
    check(z2.style.size == 72, "leaves other zone untouched")

    window._on_overlay_released()
    again = AppConfig.load(tmp / "config.json")
    check(again.active_preset().zones[0].style.size == 90,
          "release saves style to config")

    window._toggle_overlay(False)
    check(not window.frame_view.overlay_visible(), "overlay toggles off")
    window.close()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_results_deleted()
    test_results_flagged()
    test_suggestions_button()
    test_group_dialog()
    test_main_window_overlay()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
