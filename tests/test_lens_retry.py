"""Google Lens retry handling: per-call retries, per-line status, and table Retry button.

Replaces ``venv-lens`` with a mock worker script using the exact JSON-line protocol while
injecting controlled errors, exits, or stale responses without touching the network.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtWidgets import QApplication

from qiroocr.config import AppConfig
from qiroocr.lens.client import LensClient, LensUnavailable
from qiroocr.models import ExtractedSub
from qiroocr.results_panel import ResultsPanel

FAILURES: list[str] = []

# Mock worker controlled via VSE_FAKE_MODE:
#   ok          -> always succeeds
#   fail_n=<k>  -> first k OCR calls return an error, then succeed
#   die_n=<k>   -> exits mid-call on the k-th OCR call, succeeds on relaunch
#   always_fail -> fails every OCR call
FAKE = r'''
import json, os, sys
from pathlib import Path

mode = os.environ.get("VSE_FAKE_MODE", "ok")
counter = Path(os.environ["VSE_FAKE_COUNTER"])


def bump():
    n = int(counter.read_text() or "0") + 1
    counter.write_text(str(n))
    return n


for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    cmd = req.get("cmd")
    rid = req.get("id")
    if cmd == "quit":
        break
    if cmd == "ping":
        print(json.dumps({"id": rid, "ok": True}), flush=True)
        continue

    n = bump()
    if mode == "always_fail":
        print(json.dumps({"id": rid, "ok": False, "error": "simulated error"}), flush=True)
    elif mode.startswith("fail_n="):
        k = int(mode.split("=")[1])
        if n <= k:
            print(json.dumps({"id": rid, "ok": False, "error": "transient error"}), flush=True)
        else:
            print(json.dumps({"id": rid, "ok": True, "text": f"OK{n}"}), flush=True)
    elif mode.startswith("die_n="):
        k = int(mode.split("=")[1])
        if n == k:
            sys.exit(9)          # crash mid-request
        print(json.dumps({"id": rid, "ok": True, "text": f"OK{n}"}), flush=True)
    else:
        print(json.dumps({"id": rid, "ok": True, "text": f"OK{n}"}), flush=True)
'''


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


class FakeEnv:
    """AppConfig pointing to a mock worker script with a persistent call counter."""

    def __init__(self, tmp: Path, mode: str, **lens) -> None:
        self.dir = tmp
        self.counter = tmp / "count.txt"
        self.counter.write_text("0")
        self.worker = tmp / "fake_worker.py"
        self.worker.write_text(FAKE, encoding="utf-8")
        os.environ["VSE_FAKE_MODE"] = mode
        os.environ["VSE_FAKE_COUNTER"] = str(self.counter)

        self.cfg = AppConfig.load(tmp / "config.json")
        self.cfg.validation["enabled"] = False
        self.cfg.lens.update({"enabled": True, "retry_delay_ms": 0, "timeout_s": 8, **lens})
        # Mock worker runs under the app's own Python executable.
        self.cfg.lens["venv_python"] = sys.executable

    def client(self) -> LensClient:
        client = LensClient(self.cfg)
        # Redirect real worker path to the mock script.
        import qiroocr.lens.client as mod
        mod._WORKER = self.worker
        return client

    def calls(self) -> int:
        return int(self.counter.read_text() or "0")


def test_retry_transient() -> None:
    print("\n[retrying a transient failure]")
    with tempfile.TemporaryDirectory() as tmp:
        env = FakeEnv(Path(tmp), "fail_n=2", retries=2)
        client = env.client()
        try:
            text = client.ocr(env.worker, "zh")     # path unused by mock worker
            check(text == "OK3", f"third attempt returns text: {text!r}")
            check(client.retries_used == 2, f"recorded 2 retries: {client.retries_used}")
            check(env.calls() == 3, f"called 3 times total: {env.calls()}")
        finally:
            client.close()


def test_retry_exhausted() -> None:
    print("\n[when retries are exhausted]")
    with tempfile.TemporaryDirectory() as tmp:
        env = FakeEnv(Path(tmp), "always_fail", retries=2)
        client = env.client()
        try:
            raised = False
            try:
                client.ocr(env.worker, "zh")
            except LensUnavailable as exc:
                raised = True
                check("simulated error" in str(exc), f"preserves real error: {exc}")
            check(raised, "raises LensUnavailable once retries run out")
            check(env.calls() == 3, f"tried 3 times (1 + 2): {env.calls()}")
        finally:
            client.close()


def test_worker_death() -> None:
    print("\n[relaunches worker after crash]")
    with tempfile.TemporaryDirectory() as tmp:
        env = FakeEnv(Path(tmp), "die_n=1", retries=2)
        client = env.client()
        try:
            text = client.ocr(env.worker, "zh")
            check(text.startswith("OK"), f"second attempt succeeds: {text!r}")
            check(client.restarts >= 1, f"worker restarted: {client.restarts}")
        finally:
            client.close()


def test_missing_venv_not_retried() -> None:
    print("\n[missing venv fails immediately without retries]")
    with tempfile.TemporaryDirectory() as tmp:
        env = FakeEnv(Path(tmp), "ok", retries=3)
        env.cfg.lens["venv_python"] = str(Path(tmp) / "missing.exe")
        client = LensClient(env.cfg)
        raised = False
        try:
            client.ocr("x", "zh")
        except LensUnavailable as exc:
            raised = True
            check(exc.retryable is False, "error marked non-retryable")
            check("setup_lens" in str(exc), "message explains setup fix")
        check(raised, "raises immediately")
        check(client.retries_used == 0, "wastes zero retries on permanent misconfig")


def test_stale_response_ignored() -> None:
    print("\n[stale queue response ignored]")
    with tempfile.TemporaryDirectory() as tmp:
        env = FakeEnv(Path(tmp), "ok")
        client = env.client()
        try:
            client.start()
            # Inject a stale reply from an unrelated request id into output queue.
            client._out.put('{"id": 999, "ok": true, "text": "STALE"}')
            text = client.ocr(env.worker, "zh")
            check(text != "STALE", f"ignores stale reply and reads real one: {text!r}")
        finally:
            client.close()


def make_sub(text: str, status: str = "", error: str = "") -> ExtractedSub:
    sub = ExtractedSub(zone_id="z1", zone_name="Dialogues", style_name="D",
                       frame_start=10, frame_end=30, text=text, confidence=0.5,
                       best_frame=20)
    sub.lens_status = status
    sub.lens_error = error
    return sub


def test_model_state() -> None:
    print("\n[per-line Lens retry state]")
    sub = make_sub("abc")
    check(sub.needs_lens_retry() is False, "untried line needs no retry")

    sub.mark_lens_failed("timeout")
    check(sub.lens_status == "failed" and sub.needs_lens_retry(),
          "failed line requests retry")
    check(sub.lens_error == "timeout", "keeps error reason for tooltip")

    sub.mark_lens_ok()
    check(sub.lens_status == "ok" and not sub.needs_lens_retry(),
          "resolved line no longer needs retry")
    check(sub.lens_error == "", "clears previous error")

    sub.mark_lens_failed("interrupted", pending=True)
    check(sub.lens_status == "pending" and sub.needs_lens_retry(),
          "pending line also requests retry")

    sub.discard("language")
    check(sub.needs_lens_retry() is False,
          "discarded line needs no retry since it is excluded from output")


def test_panel_button() -> None:
    print("\n[Retry Lens table button]")
    panel = ResultsPanel()
    ok = make_sub("good", "ok")
    bad = make_sub("bad", "failed", "network down")
    panel.set_results([ok, bad], 25.0, 85.0)

    check(panel._retry_btn.isVisibleTo(panel), "visible when retries are pending")
    check("(1)" in panel._retry_btn.text(),
          f"shows count: {panel._retry_btn.text()!r}")

    row = 0 if panel._rows[0] is bad else 1
    source_cell = panel.table.item(row, 6)
    check("⚠" in source_cell.text(), f"row shows warning icon: {source_cell.text()!r}")
    check("network down" in source_cell.toolTip(),
          "tooltip explains failure reason")

    requested = []
    panel.lens_retry_requested.connect(lambda: requested.append(1))
    panel._retry_btn.click()
    check(requested == [1], "button emits lens_retry_requested")

    # Button disappears once resolved.
    bad.mark_lens_ok()
    panel.set_results([ok, bad], 25.0, 85.0)
    check(not panel._retry_btn.isVisibleTo(panel),
          "disappears when no retries remain")


def test_refine_marks_pending() -> None:
    print("\n[remaining lines marked pending when aborted]")
    from qiroocr.lens.refine import pending_retries

    a, b, c = make_sub("a"), make_sub("b"), make_sub("c")
    b.mark_lens_failed("x")
    c.mark_lens_failed("x", pending=True)
    found = pending_retries({"z1": [a, b, c]})
    check(len(found) == 2 and a not in found,
          f"collects failed and pending lines: {len(found)}")


if __name__ == "__main__":
    app = QApplication.instance() or QApplication(sys.argv)
    test_retry_transient()
    test_retry_exhausted()
    test_worker_death()
    test_missing_venv_not_retried()
    test_stale_response_ignored()
    test_model_state()
    test_panel_button()
    test_refine_marks_pending()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
