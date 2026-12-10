"""Subtitle editor: headless smoke test (split / merge / shift / undo)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtWidgets import QApplication

from qiroocr.editor import SubtitleEditor, format_ass, parse_ass
from qiroocr.models import ExtractedSub

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


class FakeTimeline:
    def __init__(self, fps: float, n: int = 200) -> None:
        self.fps = fps
        self.times = [i / fps for i in range(n)]
        self.final = n / fps
        self.applied: list = []

    def apply(self, sub: ExtractedSub) -> None:
        self.applied.append(sub)
        sub.start_time = sub.frame_start / self.fps
        sub.end_time = (sub.frame_end + 1) / self.fps
        for point in sub.track or []:
            if "frame" in point:
                point["time"] = point["frame"] / self.fps

    def seconds(self, frame: int) -> float:
        frame = max(0, int(frame))
        return self.times[frame] if frame < len(self.times) else self.final

    def index(self, seconds: float) -> int:
        return max(0, min(len(self.times), int(round(float(seconds) * self.fps))))


class FakeCapture:
    def __init__(self, n: int = 200, w: int = 160, h: int = 90) -> None:
        self.n = n
        self.pos = 0
        self._frames = [np.full((h, w, 3), (i * 7) % 255, np.uint8) for i in range(n)]

    def get(self, prop: int):
        return {7: self.n, 5: 25.0, 1: self.pos}.get(prop, 0)

    def set(self, _prop: int, value) -> bool:
        self.pos = max(0, int(value))
        return True

    def read(self):
        if 0 <= self.pos < self.n:
            frame = self._frames[self.pos]
            self.pos += 1
            return True, frame
        return False, None


def make_sub(text: str, start: int, end: int, *, deleted: bool = False) -> ExtractedSub:
    sub = ExtractedSub(
        zone_id="z1", zone_name="Dialogues", style_name="Dialogues",
        frame_start=start, frame_end=end, text=text,
        confidence=0.92, best_frame=start,
    )
    if deleted:
        sub.discard("manual")
    return sub


def build(app: QApplication) -> tuple[SubtitleEditor, list[ExtractedSub], FakeTimeline, FakeCapture]:
    del app
    fps = 25.0
    subs = [
        make_sub("你好世界", 10, 20),
        make_sub("第二行", 30, 40),
        make_sub("第三行", 50, 60),
        make_sub("deleted", 70, 80, deleted=True),
    ]
    cap = FakeCapture()
    timeline = FakeTimeline(fps)
    editor = SubtitleEditor()
    editor.resize(960, 720)
    hits = {"changed": 0, "closed": 0}
    editor.changed.connect(lambda: hits.__setitem__("changed", hits["changed"] + 1))
    editor.closed.connect(lambda: hits.__setitem__("closed", hits["closed"] + 1))
    editor._hits = hits  # type: ignore[attr-defined]
    editor.load(subs, fps, cap, timeline)
    return editor, subs, timeline, cap


def test_time_helpers() -> None:
    print("\n[H:MM:SS.cc timestamps]")
    check(format_ass(0) == "0:00:00.00", "zero")
    check(format_ass(3661.23) == "1:01:01.23", f"1h1m1s: {format_ass(3661.23)}")
    check(abs(parse_ass("1:01:01.23") - 3661.23) < 0.005, "roundtrips formatted time")
    check(abs(parse_ass("1:02.50") - 62.5) < 0.005, "accepts MM:SS.cc")


def test_load_and_deleted(app: QApplication) -> None:
    print("\n[load and deleted rows]")
    editor, subs, _tl, _cap = build(app)
    check(editor.subs() is subs, "subs() returns the backing list")
    visible = [s.text for s in editor._rows]
    check(visible == ["你好世界", "第二行", "第三行"], f"hides deleted lines: {visible}")
    check(editor._table.rowCount() == 3, f"3 visible rows: {editor._table.rowCount()}")
    editor._show_deleted.setChecked(True)
    texts = [s.text for s in editor._rows]
    check("deleted" in texts and len(editor._rows) == 4, f"Show deleted reveals hidden line: {texts}")
    editor.select_subs([subs[3]])
    editor.restore_selected()
    check(subs[3].deleted is False, "Restore clears deleted flag")
    check(subs[3].original, "records original on edit")
    editor.undo()
    check(subs[3].deleted is True, "undo Restore")
    editor._show_deleted.setChecked(False)
    editor.close()


def test_split_merge_shift_undo(app: QApplication) -> None:
    print("\n[split, merge, shift, and undo]")
    editor, subs, timeline, _cap = build(app)
    first = subs[0]
    editor.select_subs([first])
    editor.seek(15)
    cursor = editor._text.textCursor()
    cursor.setPosition(2)
    editor._text.setTextCursor(cursor)
    n_before = len(editor.subs())
    applied_before = len(timeline.applied)
    editor.split_current()

    live = [s for s in editor.subs() if not s.deleted]
    parts = [s for s in live if s is first or s.text == "世界"]
    check(len(editor.subs()) == n_before + 1, f"split adds a line: {len(editor.subs())}")
    check(first.text == "你好", f"text before cursor: {first.text!r}")
    check(first.frame_start == 10 and first.frame_end == 14,
          f"first half 10-14: {first.frame_start}-{first.frame_end}")
    other = next(s for s in editor.subs() if s is not first and s.text == "世界")
    check(other.frame_start == 15 and other.frame_end == 20,
          f"second half 15-20: {other.frame_start}-{other.frame_end}")
    check(first.edited and other.edited, "both halves marked edited")
    check(first.original and first.original.get("text") == "你好世界",
          "original on first line preserves full text")
    check(len(timeline.applied) > applied_before, "timeline.apply called after frame change")
    check(first.start_time == first.frame_start / 25.0, f"start time: {first.start_time}")
    check(abs(first.end_time - (first.frame_end + 1) / 25.0) < 1e-9, "exclusive end time")

    editor.undo()
    check(len(editor.subs()) == n_before, "undo split removes new line")
    check(first.text == "你好世界" and first.frame_start == 10 and first.frame_end == 20,
          f"original restored: {first.text!r} {first.frame_start}-{first.frame_end}")
    editor.redo()
    check(first.text == "你好" and any(s.text == "世界" for s in editor.subs()),
          "redo split")
    editor.undo()

    editor.select_subs([subs[0], subs[1]])
    editor.merge_selected()
    check(subs[0].text == "你好世界第二行", f"CJK merge without space: {subs[0].text!r}")
    check(subs[0].frame_start == 10 and subs[0].frame_end == 40,
          f"combined frame range: {subs[0].frame_start}-{subs[0].frame_end}")
    check(subs[1].deleted and subs[1].removed_by == "grouped", "second line marked grouped")
    check(subs[0].edited and subs[0].source == "manual", "merged line marked manual")
    editor.undo()
    check(subs[0].text == "你好世界" and not subs[1].deleted,
          "undo merge restores text and second line")

    editor.select_subs([subs[2]])
    start, end = subs[2].frame_start, subs[2].frame_end
    editor.shift_selected(10, "frames")
    check(subs[2].frame_start == start + 10 and subs[2].frame_end == end + 10,
          f"shift +10 frames: {subs[2].frame_start}-{subs[2].frame_end}")
    check(subs[2].edited, "shift marks edited")
    check(abs((subs[2].start_time or 0) - subs[2].frame_start / 25.0) < 1e-9,
          "timestamps recalculated after shift")
    editor.undo()
    check(subs[2].frame_start == start and subs[2].frame_end == end, "undo shift")

    editor.shift_selected(80, "ms")  # 80 ms * 25 fps = 2 frames
    check(subs[2].frame_start == start + 2, f"shift 80 ms = 2 frames: {subs[2].frame_start}")
    editor.undo()

    check(editor._hits["changed"] > 0, "changed() emitted on edits")
    editor.close()


def test_text_timing_insert_delete(app: QApplication) -> None:
    print("\n[text, timings, insert, delete, snap]")
    editor, subs, _tl, cap = build(app)
    first = subs[0]
    editor.select_subs([first])

    editor._text.setPlainText("改过的")
    QApplication.processEvents()
    check(first.text == "改过的" and first.source == "manual" and first.edited,
          f"editing text box: {first.text!r} {first.source}")
    editor.undo()
    check(first.text == "你好世界", f"undo text: {first.text!r}")

    editor.seek(12)
    editor.set_start_here()
    check(first.frame_start == 12, f"start at current frame: {first.frame_start}")
    editor.seek(18)
    editor.set_end_here()
    check(first.frame_end == 18, f"end at current frame: {first.frame_end}")
    editor.nudge_start(-1)
    check(first.frame_start == 11, f"nudge start -1: {first.frame_start}")
    editor.nudge_end(1)
    check(first.frame_end == 19, f"nudge end +1: {first.frame_end}")
    editor.undo()
    editor.undo()
    editor.undo()
    editor.undo()
    check(first.frame_start == 10 and first.frame_end == 20, "undo timing edits")

    n = len(editor.subs())
    editor.select_subs([subs[1]])
    editor.duplicate_current()
    check(len(editor.subs()) == n + 1, "duplicate appends a line")
    dup = editor.current_sub()
    check(dup is not None and dup is not subs[1] and dup.text == subs[1].text, "copies text")
    editor.undo()
    check(len(editor.subs()) == n, "undo duplicate")

    editor.seek(100)
    editor.insert_after_current()
    check(len(editor.subs()) == n + 1, "insert adds a line")
    newbie = editor.current_sub()
    check(newbie is not None and newbie.text == "" and newbie.frame_start == 100,
          f"blank line at current frame: {None if newbie is None else newbie.frame_start}")
    check(newbie is not None and newbie.source == "manual" and newbie.edited, "manual source")
    editor.undo()

    editor.select_subs([subs[1]])
    editor.snap_end_to_next()
    check(subs[1].frame_end == subs[2].frame_start - 1,
          f"snaps end to next: {subs[1].frame_end} vs {subs[2].frame_start}")
    editor.undo()

    editor.select_subs([subs[1]])
    editor.delete_selected()
    check(subs[1].deleted and subs[1].removed_by == "manual", "Del marks line deleted")
    check(subs[1] not in editor._rows, "disappears from table")
    editor.undo()
    check(not subs[1].deleted, "undo delete")

    editor.seek(5)
    check(cap.pos in (5, 6), f"seek moves capture: pos={cap.pos}")
    editor.play_current_line()
    QApplication.processEvents()
    editor._set_playing(False)
    check(True, "play line completes cleanly")

    editor._back.click()
    check(editor._hits["closed"] == 1, "Back emits closed()")
    editor.close()


def test_api_and_overlay(app: QApplication) -> None:
    print("\n[public API and overlay]")
    editor, subs, _tl, _cap = build(app)
    check(hasattr(editor, "load") and hasattr(editor, "subs"), "load / subs")
    check(editor.changed is not None and editor.closed is not None, "changed / closed signals")
    editor.select_subs([subs[0]])
    check(editor._preview._text == "你好世界", f"overlay renders line: {editor._preview._text!r}")
    editor.seek(subs[0].frame_start)
    check(editor._preview._qimg is not None, "seek decodes a frame")
    editor.close()


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_time_helpers()
    test_load_and_deleted(app)
    test_split_merge_shift_undo(app)
    test_text_timing_insert_delete(app)
    test_api_and_overlay(app)
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
