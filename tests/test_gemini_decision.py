"""Gemini Decision validator tests (mock API server, no network or real key)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from qiroocr.validation import gemini_decision as gd
from qiroocr.validation.client import OneJevClient, ValidationUnavailable, backend_of, model_signature, remote_allowed

FAILURES: list[str] = []


def check(name: str, ok: bool, extra: str = "") -> None:
    print(("  OK    " if ok else "  FAIL  ") + name + (f"  ({extra})" if extra else ""))
    if not ok:
        FAILURES.append(name)
    if "pytest" in sys.modules:
        assert ok, f"{name} ({extra})" if extra else name


class FakeApi:
    """Mocks /v1beta/decisions and /v1beta/models/<model>; ``script`` controls each POST response."""

    def __init__(self):
        self.requests: list[dict] = []
        self.script: list = []                 # HTTP status codes to return before succeeding (429, 500...)
        self.retry_after = "0"
        self.body_429 = '{"error":{"message":"Rate limit exceeded (limit: 50000 input tokens per minute)","code":"too_many_requests"}}'
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, text, headers=None):
                data = text.encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, json.dumps({"name": "models/gemini-decision-1"}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(body)
                if owner.script:
                    code = owner.script.pop(0)
                    text = owner.body_429 if code == 429 else '{"error":{"message":"fallo"}}'
                    return self._send(code, text, {"Retry-After": owner.retry_after})
                answers = {}
                for name, q in body["questions"].items():
                    if q["type"] == "noul":
                        answers[name] = {"noul": 0.9, "confidence": 0.9, "type": "noul"}
                    else:
                        keys = list(q["criteria"])
                        probs = {k: (0.9 if i == 0 else 0.1 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
                        answers[name] = {"choice": keys[0], "confidence": 0.9, "probabilities": probs, "type": "choice"}
                self._send(200, json.dumps({"answers": answers, "usage": {"total_input_tokens": 1300}}))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1beta"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def cfg_for(tmp: str) -> dict:
    return {"backend": "gemini", "cache_dir": tmp, "enabled": True}


def test_request_conversion():
    media = {"state": {"task": "Inspect"}, "media": [{"type": "image", "data": "data:image/jpeg;base64,AAAA"}],
             "questions": {"q": {"type": "noul", "instructions": "x"}}}
    req = gd.to_request(media)
    check("OneJev payload converts to decisions.create",
          req["model"] == "gemini-decision-1" and req["input"][0] == {"type": "text", "text": "Inspect"}
          and req["input"][1] == {"type": "image", "data": "AAAA", "mime_type": "image/jpeg"}, str(req)[:120])
    images = {"state": {"task": "T"}, "images": ["data:image/png;base64,BBBB", "data:image/png;base64,CCCC"],
              "questions": {"q": {"type": "noul", "instructions": "x"}}}
    req = gd.to_request(images)
    check("multi-image request (fast mode): one part per image in order",
          [p.get("data") for p in req["input"][1:]] == ["BBBB", "CCCC"])
    check("gemini backend: Google URL, remote allowed, own signature",
          backend_of({"backend": "gemini"}) == "gemini" and remote_allowed({"backend": "gemini"})
          and model_signature({"backend": "gemini"}) == "gemini:gemini-decision-1")


def _with_api(fn):
    api = FakeApi()
    old_api, old_key = gd.API, gd.api_key
    gd.API, gd.api_key = api.url, lambda: "clave-falsa"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            fn(api, tmp)
    finally:
        gd.API, gd.api_key = old_api, old_key
        api.close()


def test_inspect_end_to_end():
    def body(api, tmp):
        client = OneJevClient(cfg_for(tmp))
        check("ping returns model name", client.ping() == "gemini-decision-1")
        image = np.full((40, 200, 3), 255, np.uint8)
        d = client.inspect(image, ["你好", "你妤"])
        check("inspect parses response like OneJev",
              d["has_text"] == 0.9 and d["text"] == "你好" and abs(d["reading_probability"] - 0.9) < 1e-9
              and d["kind"] == "dialogue", str(d))
        sent = api.requests[0]
        check("request carries image, reading prompt, and candidate readings",
              sent["input"][1]["type"] == "image" and sent["questions"]["reading"]["criteria"]["c0"] == "你好"
              and sent["questions"]["reading"]["criteria"]["none"])
        n = len(api.requests)
        client.inspect(image, ["你好", "你妤"])
        check("second identical query hits cache", len(api.requests) == n)

    _with_api(body)


def test_rate_limit_retry_and_daily_quota():
    def body(api, tmp):
        client = OneJevClient(cfg_for(tmp))
        client.ping()
        image = np.full((40, 200, 3), 255, np.uint8)
        api.script = [429]
        started = time.monotonic()
        d = client.inspect(image, ["甲"])
        check("per-minute 429 retries and succeeds", d["text"] == "甲" and len(api.requests) == 2,
              f"{time.monotonic() - started:.1f}s")
        api.script = [429]
        api.body_429 = '{"error":{"message":"Quota exceeded per day for gemini-decision-1","code":"too_many_requests"}}'
        try:
            client.inspect(np.full((40, 200, 3), 200, np.uint8), ["乙"])
            check("exhausted daily quota fails immediately without retry", False)
        except ValidationUnavailable as exc:
            check("exhausted daily quota fails immediately without retry",
                  "quota" in str(exc).lower() and len(api.requests) == 3, str(exc)[:80])

    _with_api(body)


def test_limiter_and_cancel():
    limiter = gd._Limiter()
    now = time.monotonic()
    limiter.entries = [[now - 10, 40000], [now - 50, 6000]]
    t = time.monotonic()
    limiter.reserve(1000, 47500)
    check("does not wait when window has headroom", time.monotonic() - t < 0.5)
    limiter.entries = [[time.monotonic(), 47000]]
    try:
        limiter.reserve(2000, 47500, cancelled=lambda: True)
        check("cancelling while waiting aborts immediately", False)
    except gd.GeminiDecisionCancelled:
        check("cancelling while waiting aborts immediately", True)
    check("cancellation subclasses KeyboardInterrupt",
          issubclass(gd.GeminiDecisionCancelled, KeyboardInterrupt))


def test_missing_key():
    import qiroocr.gemini.client as gc
    old = gc.resolve_key
    gc.resolve_key = lambda cfg: ""
    try:
        try:
            gd.api_key()
            check("missing Gemini key reports error", False)
        except gd.GeminiDecisionError as exc:
            check("missing Gemini key reports error", exc.fatal and "Settings" in str(exc))
    finally:
        gc.resolve_key = old


def main() -> None:
    for fn in (test_request_conversion, test_inspect_end_to_end, test_rate_limit_retry_and_daily_quota,
               test_limiter_and_cancel, test_missing_key):
        print(fn.__name__)
        fn()
    print("\n" + ("ALL OK" if not FAILURES else f"{len(FAILURES)} FAILURES: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
