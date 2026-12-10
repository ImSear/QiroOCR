"""Session autosave: persistence, recovery, and resume checkpoints."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from qiroocr import session as sess
from qiroocr.config import AppConfig
from qiroocr.extraction.pipeline import ExtractionCancelled, VideoInfo, extract
from qiroocr.extraction.runner import result_from_session
from qiroocr.models import ExtractedSub, Preset, StyleSpec, Zone, ZoneReport

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def make_sub(text: str, start: int, end: int, zone_id: str = "z1") -> ExtractedSub:
    return ExtractedSub(zone_id=zone_id, zone_name="Dialogues", style_name="D",
                        frame_start=start, frame_end=end, text=text,
                        confidence=0.9, best_frame=start,
                        boxes=[[[1.0, 2.0], [30.0, 2.0], [30.0, 20.0], [1.0, 20.0]]])


def test_sub_roundtrip() -> None:
    print("\n[subtitle survives JSON roundtrip]")
    sub = make_sub("二位", 10, 40)
    sub.lens_text = "三位"
    sub.use_source("lens")
    sub.flagged = "language"
    sub.mark_lens_failed("network dropped")
    sub.discard("grouped")

    raw = json.dumps(sub.to_dict(), ensure_ascii=False)
    back = ExtractedSub.from_dict(json.loads(raw))

    check(back.text == sub.text and back.paddle_text == "二位", "keeps both readings")
    check(back.source == "lens", "and active source")
    check(back.deleted and back.removed_by == "grouped", "reversible deletion survives roundtrip")
    check(back.flagged == "language", "review flag survives roundtrip")
    check(back.lens_status == "failed" and back.lens_error == "network dropped",
          "and Lens failure status persists for retries")
    check(back.boxes and abs(back.boxes[0][1][0] - 30.0) < 1e-9, "OCR bounding boxes preserved")
    check(abs(back.confidence - 0.9) < 1e-9, "confidence preserved")


def test_session_file() -> None:
    print("\n[session file]")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        s = sess.Session(video_path=r"C:\videos\ep01.mkv", preset_id="p1",
                         preset_name="Series", fps=24.0, width=1920, height=1080,
                         num_frames=1000)
        s.by_zone = {"z1": [make_sub("one", 10, 40), make_sub("two", 50, 80)]}
        s.reports = [ZoneReport(zone_id="z1", zone_name="Dialogues", subs=2)]
        s.phase = sess.PHASE_OCR
        s.last_frame = 300
        s.first_frame = 0
        s.total_frames = 1000

        path = folder / "s.json"
        check(s.save(path) == path, "writes file")
        check(path.exists() and not path.with_suffix(".json.tmp").exists(),
              "leaves no atomic write temp file behind")

        back = sess.load(path)
        check(back is not None, "loads back cleanly")
        check(back.total_subs() == 2, "preserves subtitle count")
        check(back.reports[0].subs == 2, "preserves zone reports")
        check(back.last_frame == 300 and back.can_resume(), "detects resumable session")
        check(back.progress_pct() == 30, f"reports progress pct: {back.progress_pct()} %")

        # Corrupted JSON file must return None cleanly.
        broken = folder / "broken.json"
        broken.write_text("{not valid json", encoding="utf-8")
        check(sess.load(broken) is None, "corrupt file returns None cleanly")


def test_paths_and_prune() -> None:
    print("\n[one session file per video and preset]")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        a = sess.path_for(r"C:\videos\ep01.mkv", "p1", folder)
        b = sess.path_for(r"C:\videos\ep01.mkv", "p2", folder)
        c = sess.path_for(r"C:\videos\ep02.mkv", "p1", folder)
        check(a != b, "different preset -> distinct session")
        check(a != c, "different video -> distinct session")
        check(a == sess.path_for(r"C:/Videos/EP01.MKV", "p1", folder),
              "same path with different casing/slashes maps to same session")
        check("ep01" in a.name, f"filename includes recognizable stem: {a.name}")

        for i in range(5):
            s = sess.Session(video_path=f"v{i}.mkv", preset_id="p")
            s.by_zone = {"z": [make_sub("x", 0, 1)]}
            s.save(folder / f"s{i}.json")
            time.sleep(0.01)          # ensure deterministic timestamp ordering

        check(len(sess.list_sessions(folder)) == 5, "lists all sessions")
        check(sess.prune(2, folder) == 3, "prunes older sessions")
        check(len(sess.list_sessions(folder)) == 2, "keeps 2 newest sessions")


def test_restore_result() -> None:
    print("\n[recover reconstructs extraction result]")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig.load(Path(tmp) / "config.json")
        s = sess.Session(video_path="ep.mkv", fps=24.0, width=1920, height=1080,
                         num_frames=500, phase=sess.PHASE_DONE)
        s.by_zone = {"z1": [make_sub("one", 10, 40), make_sub("two", 50, 80)]}
        s.reports = [ZoneReport(zone_id="z1", zone_name="Dialogues", subs=2)]

        result = result_from_session(s, cfg)
        check(result.total() == 2, "restores live lines")
        check(result.info.fps == 24.0 and result.info.width == 1920,
              "restores video metadata required for export")
        check([x.text for x in result.subs] == ["one", "two"], "sorted in time order")


# Words without shared prefix so grouping stays distinct when measuring resume.
BLOCKS = ["ALPHA", "BETA", "GAMMA"]


def make_video(path: Path, frames: int = 120) -> None:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    for i in range(frames):
        frame = np.full((360, 640, 3), 20, np.uint8)
        cv2.putText(frame, BLOCKS[min(i // 40, 2)], (60, 300), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6, (255, 255, 255), 4, cv2.LINE_AA)
        writer.write(frame)
    writer.release()


class FakeOcr:
    """Stub OCR pool returning block text by frame index without loading PaddleOCR."""

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.index = 0

    def get(self, _lang):
        return self

    def ocr(self, _crop):
        self.calls.append(self.index)
        text = BLOCKS[min(self.index // 40, 2)]
        box = [[10.0, 10.0], [200.0, 10.0], [200.0, 40.0], [10.0, 40.0]]
        return [[[box, (text, 0.95)]]]


def run_extract(video: Path, cfg, monkey, **kwargs):
    """Run extract() with stub OCR while tracking current frame index."""
    import qiroocr.extraction.pipeline as pipe

    zone = Zone(id="z1", name="Dialogues", x=0, y=250, w=640, h=100,
                style=StyleSpec(name="D"))
    original = pipe._prepare_zone_frame

    def spy(run, frame, index, *rest):
        monkey.index = index
        return original(run, frame, index, *rest)

    pipe._prepare_zone_frame = spy
    pipe.OcrPool = lambda _gpu: monkey
    try:
        return extract(video.as_posix(), [zone], cfg.globals, **kwargs)
    finally:
        pipe._prepare_zone_frame = original


def test_checkpoints_and_resume() -> None:
    print("\n[checkpoints and resume on real clip]")
    import qiroocr.extraction.pipeline as pipe

    original_pool = pipe.OcrPool
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        video = folder / "clip.mp4"
        make_video(video)
        cfg = AppConfig.load(folder / "config.json")
        cfg.globals["similar_image_threshold"] = 0     # run OCR on every frame
        cfg.globals["drop_foreign_words"] = False      # stub OCR outputs Latin tokens

        # 1) Pass cancelled midway after saving periodic checkpoints.
        saved_points: list[tuple[int, int]] = []
        state: dict = {}

        def on_checkpoint(by_zone, last, first, total):
            saved_points.append((last, sum(len(v) for v in by_zone.values())))
            state["by_zone"] = {k: list(v) for k, v in by_zone.items()}
            state["last"] = last

        ocr = FakeOcr()
        cutoff = 60

        try:
            run_extract(video, cfg, ocr,
                        on_checkpoint=on_checkpoint, checkpoint_every_s=0.0,
                        is_cancelled=lambda: ocr.index >= cutoff)
            check(False, "cancellation should raise ExtractionCancelled")
        except ExtractionCancelled:
            check(True, "cancels midway cleanly")

        check(len(saved_points) > 1, f"recorded multiple checkpoints: {len(saved_points)}")
        check(state.get("last", 0) >= cutoff - 2,
              f"latest checkpoint reached frame {state.get('last')}")
        partial_count = sum(len(v) for v in state["by_zone"].values())
        check(partial_count > 0, f"already grouped {partial_count} line(s)")

        # 2) Resume from checkpoint: must not re-run OCR on earlier frames.
        ocr2 = FakeOcr()
        _info, by_zone = run_extract(
            video, cfg, ocr2,
            resume_from=state["last"], resume_subs=state["by_zone"],
        )
        check(min(ocr2.calls) > state["last"],
              f"resumed OCR starts after cutoff (first: {min(ocr2.calls)})")
        texts = [s.text for s in by_zone["z1"]]
        check(texts[0] == "ALPHA", f"preserves pre-cutoff lines: {texts[:1]}")
        check("GAMMA" in texts, f"appends resumed lines: {texts}")

        # 3) Interrupted + resumed output matches single uninterrupted pass after merge_similar.
        from qiroocr.extraction.postprocess import merge_similar

        ocr3 = FakeOcr()
        _info3, full_res = run_extract(video, cfg, ocr3)
        thresh = float(cfg.globals.get("merge_similarity", 0.80))
        a = [s.text for s in merge_similar(by_zone["z1"], thresh)]
        b = [s.text for s in merge_similar(full_res["z1"], thresh)]
        check(a == b, f"resumed run matches full run:\n"
                      f"      full:    {b}\n"
                      f"      resumed: {a}")
        check(b == BLOCKS, f"matches expected blocks: {b}")

        # Frame coverage spans entire video with no seam gap.
        merged = merge_similar(by_zone["z1"], thresh)
        check(merged[0].frame_start == 0, "first line starts at frame 0")
        check(merged[-1].frame_end >= 118, f"last line reaches end: {merged[-1].frame_end}")
    pipe.OcrPool = original_pool


def test_saver() -> None:
    print("\n[SessionSaver]")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cfg = AppConfig.load(folder / "config.json")
        cfg.output["autosave_session"] = True
        preset = Preset(id="p1", name="Series", zones=[Zone(id="z1", name="D")])

        saver = sess.SessionSaver("ep.mkv", preset, cfg)
        saver.session.path = folder / "s.json"

        saver.on_ocr({"z1": [make_sub("one", 0, 10)]}, 120, 0, 500)
        saved = sess.load(folder / "s.json")
        check(saved is not None and saved.phase == sess.PHASE_OCR,
              "OCR checkpoint written to disk")
        check(saved.last_frame == 120, "stores latest processed frame")

        info = VideoInfo(path="ep.mkv", fps=24.0, width=1920, height=1080, num_frames=500)
        saver.on_phase(sess.PHASE_LENS, info, {"z1": [make_sub("one", 0, 10)]}, "note")
        saved = sess.load(folder / "s.json")
        check(saved.phase == sess.PHASE_LENS, "saves phase transition")
        check(saved.lens_note == "note", "preserves Lens summary note")
        check(saved.can_resume() is True,
              "later stages can resume without repeating OCR")

        check(saver.resume_point() == (-1, None), "does not report partial OCR resume point after OCR ends")

        # When autosave is disabled nothing is written.
        cfg.output["autosave_session"] = False
        other = sess.SessionSaver("ep2.mkv", preset, cfg)
        other.session.path = folder / "no.json"
        other.on_ocr({}, 5, 0, 10)
        check(not (folder / "no.json").exists(), "disabled setting writes no file")


if __name__ == "__main__":
    test_sub_roundtrip()
    test_session_file()
    test_paths_and_prune()
    test_restore_result()
    test_checkpoints_and_resume()
    test_saver()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
