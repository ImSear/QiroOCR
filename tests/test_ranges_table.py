"""Multiple ranges per zone, results table actions, and worker thread lifecycle."""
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
from qiroocr.extraction.pipeline import _merge_spans, _steps_in, extract
from qiroocr.models import (
    ExtractedSub,
    Preset,
    StyleSpec,
    Zone,
    format_time,
    normalize_ranges,
    parse_time,
)
from qiroocr.results_panel import ResultsPanel
from qiroocr.zone_panel import ZonePanel

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


# ── Ranges ───────────────────────────────────────────────────────────────────
def test_time_helpers() -> None:
    print("\n[timestamps]")
    check(parse_time("00:02:30") == 150, "HH:MM:SS")
    check(parse_time("2:30") == 150, "MM:SS")
    check(parse_time("") == 0 and parse_time("garbage") == 0, "invalid text parses as 0")
    check(format_time(150) == "00:02:30", "formats back cleanly")


def test_normalize() -> None:
    print("\n[range normalization]")
    r = normalize_ranges([{"start": "00:23:00", "end": "00:30:00"},
                          {"start": "00:02:00", "end": "00:20:00"}])
    check(r == [("00:02:00", "00:20:00"), ("00:23:00", "00:30:00")],
          f"sorts by start: {r}")

    overlapping = normalize_ranges([{"start": "00:02:00", "end": "00:10:00"},
                                    {"start": "00:08:00", "end": "00:20:00"}])
    check(overlapping == [("00:02:00", "00:20:00")],
          f"merges overlapping ranges: {overlapping}")

    inverted = normalize_ranges([{"start": "00:10:00", "end": "00:05:00"},
                                 {"start": "00:01:00", "end": "00:02:00"}])
    check(inverted == [("00:01:00", "00:02:00")], f"discards inverted range: {inverted}")

    # Empty end means "to end of video", only allowed on the final range.
    open_end = normalize_ranges([{"start": "00:05:00", "end": ""},
                                 {"start": "00:20:00", "end": "00:30:00"}])
    check(open_end == [("00:05:00", "00:20:00"), ("00:20:00", "00:30:00")],
          f"earlier open end closes where next range begins: {open_end}")

    check(normalize_ranges([]) == [("00:00:00", "")], "empty list defaults to whole video")


def test_zone_ranges() -> None:
    print("\n[zone ranges]")
    g = {"time_start": "00:00:10", "time_end": "00:09:00"}
    z = Zone(name="Song", x=0, y=0, w=10, h=10)
    check(z.effective_ranges(g) == [("00:00:10", "00:09:00")],
          "inherits global times when use_global_time=True")

    z.use_global_time = False
    z.set_ranges([("00:02:00", "00:20:00"), ("00:23:00", "00:30:00")])
    check(z.effective_ranges(g) == [("00:02:00", "00:20:00"), ("00:23:00", "00:30:00")],
          "uses custom ranges when set")
    check(z.effective_times(g) == ("00:02:00", "00:30:00"),
          f"envelope spans first start to last end: {z.effective_times(g)}")

    back = Zone.from_dict(z.to_dict())
    check(back.effective_ranges(g) == z.effective_ranges(g), "roundtrips through config.json")

    legacy = Zone.from_dict({"name": "z", "use_global_time": False,
                             "time_start": "00:01:00", "time_end": "00:04:00",
                             "rect": {"x": 0, "y": 0, "w": 5, "h": 5}})
    check(legacy.effective_ranges(g) == [("00:01:00", "00:04:00")],
          "legacy zone dict still works")


def test_spans() -> None:
    print("\n[frame spans]")
    check(_merge_spans([(0, 10), (5, 20)]) == [(0, 20)], "merges overlapping spans")
    check(_merge_spans([(0, 10), (11, 20)]) == [(0, 20)], "merges adjacent spans")
    check(_merge_spans([(0, 10), (30, 40)]) == [(0, 10), (30, 40)],
          "keeps disjoint spans separate")
    check(_steps_in(0, 9, 0, 1) == 10, "step=1 visits all 10 frames")
    check(_steps_in(0, 9, 0, 2) == 5, "step=2 visits 5 frames")
    check(_steps_in(100, 100, 0, 1) == 1, "single-frame span counts 1")


class FakeOcr:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.index = 0

    def get(self, _lang):
        return self

    def ocr(self, _crop):
        self.frames.append(self.index)
        box = [[1.0, 1.0], [50.0, 1.0], [50.0, 20.0], [1.0, 20.0]]
        return [[[box, (f"T{self.index}", 0.9)]]]


def test_extract_two_ranges() -> None:
    print("\n[extract with two ranges skips gap]")
    import cv2

    import qiroocr.extraction.pipeline as pipe

    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "clip.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 10.0, (320, 180))
        for i in range(100):                    # 10 s at 10 fps
            frame = np.full((180, 320, 3), 20, np.uint8)
            cv2.putText(frame, str(i), (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2)
            writer.write(frame)
        writer.release()

        cfg = AppConfig.load(Path(tmp) / "config.json")
        cfg.globals["similar_image_threshold"] = 0
        cfg.globals["drop_foreign_words"] = False      # mock OCR outputs Latin labels

        zone = Zone(id="z1", name="Z", x=0, y=100, w=320, h=80, style=StyleSpec(name="Z"))
        zone.use_global_time = False
        # 0-2 s and 5-7 s: frames 20..49 and 70..99 must never be processed.
        zone.set_ranges([("00:00:00", "00:00:02"), ("00:00:05", "00:00:07")])

        ocr = FakeOcr()
        original = pipe._prepare_zone_frame

        def spy(run, frame, index, *rest):
            ocr.index = index
            return original(run, frame, index, *rest)

        pipe._prepare_zone_frame = spy
        pipe.OcrPool = lambda _gpu: ocr
        try:
            _info, by_zone = extract(video.as_posix(), [zone], cfg.globals)
        finally:
            pipe._prepare_zone_frame = original

        seen = sorted(set(ocr.frames))
        check(seen, "decoded frames in active spans")
        inside = [f for f in seen if 0 <= f <= 19 or 50 <= f <= 69]
        outside = [f for f in seen if f not in inside]
        check(not outside, f"skipped all gap frames: {outside[:8]}")
        check(min(seen) == 0, f"starts in first range: {min(seen)}")
        check(any(50 <= f <= 69 for f in seen), "processes second range too")
        check(len(by_zone["z1"]) > 0, "produces extracted lines")


# ── Table ────────────────────────────────────────────────────────────────────
def make_sub(text: str, start: int, end: int, zone: str = "Dialogues",
             conf: float = 0.9) -> ExtractedSub:
    return ExtractedSub(zone_id="z1" if zone == "Dialogues" else "z2", zone_name=zone,
                        style_name="D", frame_start=start, frame_end=end, text=text,
                        confidence=conf, best_frame=start)


def test_table_actions() -> None:
    print("\n[delete and merge from results table]")
    panel = ResultsPanel()
    subs = [make_sub("one", 10, 20), make_sub("two", 30, 40),
            make_sub("three", 50, 60, zone="Signs")]
    panel.set_results(subs, 25.0, 85.0)

    panel.table.selectRow(0)
    check(panel._sel_bar.isVisibleTo(panel), "selection bar appears with 1 row selected")
    check(not panel._merge_btn.isEnabled(), "merge requires at least 2 rows")

    panel.table.selectAll()
    chosen = panel.selected_subs()
    check(len(chosen) == 3, f"all three selected rows returned: {len(chosen)}")
    check(panel._merge_btn.isEnabled(), "merge enabled cleanly")

    requested = []
    panel.merge_requested.connect(requested.append)
    panel._request_merge()
    check(len(requested) == 1 and len(requested[0]) == 3, "emits merge request for all 3")
    check([s.text for s in requested[0]] == ["one", "two", "three"],
          "ordered chronologically")

    # Bulk delete, and toggling again restores.
    panel.table.selectRow(1)
    panel._delete_selected()
    check(subs[1].deleted and subs[1].removed_by == "manual",
          "Del marks row as manually deleted")
    check(panel.table.rowCount() == 2, "removed from live table view")

    panel._show_deleted.setChecked(True)
    panel.table.selectRow(0)
    panel._delete_selected()
    check(not subs[1].deleted, "same action restores while viewing deleted")


def test_table_sorting() -> None:
    print("\n[column sorting]")
    panel = ResultsPanel()
    subs = [make_sub("b", 300, 320, conf=0.50),
            make_sub("a", 100, 120, conf=0.99),
            make_sub("c", 200, 220, zone="Signs", conf=0.75)]
    panel.set_results(subs, 25.0, 85.0)

    check([panel.table.item(r, 4).text() for r in range(3)] == ["a", "c", "b"],
          "sorted by start frame by default")

    panel._sort_by(1)                       # Zone
    zones = [panel.table.item(r, 1).text() for r in range(3)]
    check(zones == ["Dialogues", "Dialogues", "Signs"], f"sorted by zone: {zones}")
    check([panel.table.item(r, 4).text() for r in range(3)] == ["a", "b", "c"],
          "sorted by time within each zone")

    panel._sort_by(1)                       # click again: reverse
    check([panel.table.item(r, 1).text() for r in range(3)][0] == "Signs",
          "second click reverses direction")

    panel._sort_by(5)                       # Confidence
    confs = [panel.table.item(r, 5).text() for r in range(3)]
    check(confs == ["50%", "75%", "99%"], f"ascending confidence: {confs}")

    panel._sort_by(2)                       # Start
    check([panel.table.item(r, 4).text() for r in range(3)] == ["a", "c", "b"],
          "restores start-time order")


def test_zone_panel_ranges() -> None:
    print("\n[zone panel multi-range editor]")
    panel = ZonePanel()
    zone = Zone(id="z1", name="Song", x=0, y=0, w=100, h=50)
    zone.use_global_time = False
    zone.set_ranges([("00:02:00", "00:20:00")])
    preset = Preset(id="p", name="P", zones=[zone])
    panel.set_preset(preset)

    card = panel._cards[zone.id]
    check(len(card._range_rows) == 1, "one range renders one row")
    check(not card._range_rows[0]["remove"].isVisible()
          or len(card._range_rows) > 1,
          "single range hides remove button")

    card._on_add_range()
    check(len(card._range_rows) == 2, "adds second range row")

    card._range_rows[1]["start"].setTime(_qtime("00:23:00"))
    card._range_rows[1]["end"].setTime(_qtime("00:30:00"))
    check(len(zone.ranges) == 2, f"model holds both ranges: {zone.ranges}")
    check(zone.effective_ranges({}) == [("00:02:00", "00:20:00"),
                                        ("00:23:00", "00:30:00")],
          f"effective ranges match: {zone.effective_ranges({})}")

    card._remove_range(card._range_rows[1]["widget"])
    check(len(zone.ranges) == 1, "removes second range")
    check(zone.effective_ranges({}) == [("00:02:00", "00:20:00")], "first range preserved")


def test_add_range_with_open_end() -> None:
    """Adding a second range succeeds even when the first ends at 00:00:00 (to end)."""
    print("\n[adding segments when first range ends at video end]")
    panel = ZonePanel()
    zone = Zone(id="z1", name="Song", x=0, y=0, w=100, h=50)
    zone.use_global_time = False       # end defaults to 00:00:00 (open end)
    preset = Preset(id="p", name="P", zones=[zone])
    panel.set_preset(preset)
    card = panel._cards["z1"]

    card._on_add_range()
    check(len(card._range_rows) == 2, f"second row appears: {len(card._range_rows)}")
    check(len(zone.ranges) == 2, f"model stores both ranges: {zone.ranges}")

    # Panel refresh triggered after edits must not discard the new row.
    panel.refresh_zone("z1")
    check(len(card._range_rows) == 2, "both rows remain after panel refresh")

    card._range_rows[0]["start"].setTime(_qtime("00:02:00"))
    card._range_rows[0]["end"].setTime(_qtime("00:20:00"))
    card._range_rows[1]["start"].setTime(_qtime("00:23:00"))
    card._range_rows[1]["end"].setTime(_qtime("00:30:00"))
    panel.refresh_zone("z1")
    check(zone.effective_ranges({}) == [("00:02:00", "00:20:00"),
                                        ("00:23:00", "00:30:00")],
          f"edited bounds preserved: {zone.effective_ranges({})}")

    card._on_add_range()
    check(len(zone.ranges) == 3, f"can keep adding ranges: {len(zone.ranges)}")


def test_open_end_not_swallowing() -> None:
    print("\n[open end does not swallow later segments]")
    r = normalize_ranges([{"start": "00:02:00", "end": ""},
                          {"start": "00:23:00", "end": "00:30:00"}])
    check(len(r) == 2, f"keeps both ranges: {r}")
    check(r[0] == ("00:02:00", "00:23:00"),
          "open end closes at next range start")

    single = normalize_ranges([{"start": "00:05:00", "end": ""}])
    check(single == [("00:05:00", "")], "single range retains open end")

    last = normalize_ranges([{"start": "00:02:00", "end": "00:10:00"},
                             {"start": "00:20:00", "end": ""}])
    check(last == [("00:02:00", "00:10:00"), ("00:20:00", "")],
          f"final range keeps open end: {last}")


def _qtime(text: str):
    from PySide6.QtCore import QTime

    return QTime.fromString(text, "HH:mm:ss")


def test_worker_retire() -> None:
    print("\n[finished thread released without aborting process]")
    from PySide6.QtCore import QThread

    from qiroocr.main_window import MainWindow

    with tempfile.TemporaryDirectory() as tmp:
        win = MainWindow(config_path=Path(tmp) / "config.json")

        class ShortJob(QThread):
            def run(self):
                pass

        worker = ShortJob()
        win._worker = worker
        worker.start()
        win._retire_worker()

        check(win._worker is None, "window releases reference")
        check(worker.isFinished(), "only after thread has actually finished")
        check(not win._retired, "no lingering retired reference kept")
        win.close()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_time_helpers()
    test_normalize()
    test_zone_ranges()
    test_spans()
    test_extract_two_ranges()
    test_table_actions()
    test_table_sorting()
    test_zone_panel_ranges()
    test_add_range_with_open_end()
    test_open_end_not_swallowing()
    test_worker_retire()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
