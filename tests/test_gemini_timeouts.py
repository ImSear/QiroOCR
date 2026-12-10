"""Gemini must not wait forever: per-request and per-video-phase timeout caps."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.gemini.client import GeminiClient, GeminiError
from qiroocr.gemini.video import VideoJob

FAILURES: list[str] = []
MODE = {"value": "503"}


@pytest.fixture
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1beta"
    finally:
        server.shutdown()
        server.server_close()


def check(name: str, ok: bool, extra: str = "") -> None:
    assert ok, f"{name} ({extra})" if extra else name


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if MODE["value"] == "hang":
            time.sleep(20)
            return
        body = json.dumps({"error": {"message": "overloaded"}}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silencio
        pass


def client(url: str, **extra) -> GeminiClient:
    cfg = {"api_key": "test", "endpoint": url, "timeout_s": 1, "retries": 6, "model": "m", **extra}
    return GeminiClient(cfg)


def test_client(url: str) -> None:
    MODE["value"] = "503"
    t0 = time.monotonic()
    try:
        client(url, max_call_s=4).generate("hello", [], {"type": "ARRAY"})
        check("continuous 503: fails within cap", False)
    except GeminiError as exc:
        took = time.monotonic() - t0
        check("continuous 503: gives up within cap (not 7 retries)", took < 8, f"{took:.1f} s")
        check("preserves 503 status (allows fallback model)", exc.code == 503 and exc.overloaded)

    MODE["value"] = "hang"
    t0 = time.monotonic()
    try:
        client(url, max_call_s=3).generate("hello again", [], {"type": "ARRAY"})
        check("hung server: fails within cap", False)
    except GeminiError:
        took = time.monotonic() - t0
        check("hung server: does not exceed cap", took < 8, f"{took:.1f} s")

    cancelled = {"on": False}
    c = GeminiClient({"api_key": "test", "endpoint": url, "timeout_s": 1, "model": "m", "max_call_s": 60},
                     lambda: cancelled["on"])
    cancelled["on"] = True
    try:
        c.generate("third", [], {"type": "ARRAY"})
        check("cancel stops request", False)
    except GeminiError as exc:
        check("cancel stops request", str(exc) == "cancelled")


def test_fix_texts_limit() -> None:
    """Stalled text batches: phase terminates on timeout and reports skipped count without hanging."""
    import numpy as np
    from types import SimpleNamespace

    import qiroocr.lens.crops as crops
    from qiroocr.gemini import refine
    from qiroocr.models import ExtractedSub

    crops.crop_for = lambda cap, sub, zone, cfg: np.zeros((40, 200, 3), np.uint8)

    class SlowClient:
        abort = False

        def generate(self, *args, **kwargs):
            for _ in range(100):
                if self.abort:
                    raise GeminiError("cancelled", fatal=True)
                time.sleep(0.1)
            return []

    subs = [ExtractedSub("z", "Dialogues", "Dialogues", i * 10, i * 10 + 5, f"text {i}", 0.9, i * 10)
            for i in range(30)]
    cfg = SimpleNamespace(gemini={"text_max_s": 1.0, "batch": 12, "text_workers": 3},
                          validation={})
    t0 = time.monotonic()
    out = refine.fix_texts(None, [SimpleNamespace(id="z")], {"z": subs}, cfg, SlowClient(), None, None)
    took = time.monotonic() - t0
    check("fix_texts finishes by timeout with stalled batches", took < 5, f"{took:.1f} s")
    check("reports unreviewed batches", "not reviewed" in out or "unreviewed" in out, out)


def test_video_wait() -> None:
    job = VideoJob.__new__(VideoJob)
    job.max_wait_s = 1.0
    job._abandoned = False
    job._outer_cancelled = None
    job.status = "uploading video"
    job.error = None
    job.result = None
    job._thread = threading.Thread(target=lambda: time.sleep(10), daemon=True)
    job._thread.start()
    t0 = time.monotonic()
    try:
        job.wait()
        check("VideoJob.wait respects timeout cap", False)
    except GeminiError as exc:
        took = time.monotonic() - t0
        check("VideoJob.wait respects timeout cap", took < 4 and "uploading" in str(exc), f"{took:.1f} s")
        check("signals thread to stop", job._abandoned and job.is_cancelled())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1beta"
    test_client(url)
    test_fix_texts_limit()
    test_video_wait()
    server.shutdown()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)