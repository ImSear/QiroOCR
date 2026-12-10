"""Google Lens worker process running inside ``venv-lens``.

Isolated from the main app environment because ``chrome-lens-py`` requires
protobuf >= 6, avoiding dependency conflicts and allowing local engines to unload.

Protocol: one JSON request per stdin line, one JSON response per stdout line:

    {"id": 1, "cmd": "ocr", "path": "C:/.../crop.png", "lang": "zh"}
    {"id": 1, "ok": true, "text": "..."}

stdout is reserved for JSON responses; diagnostics go to stderr.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys

logging.basicConfig(level=logging.ERROR, stream=sys.stderr)

_api = None


def _respond(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _get_api():
    """Create LensAPI once and reuse its HTTP session across requests."""
    global _api
    if _api is None:
        from chrome_lens_py import LensAPI

        _api = LensAPI()
    return _api


def _extract_text(result) -> str:
    """Flatten known chrome-lens-py response shapes into plain text."""
    if not isinstance(result, dict):
        return str(result or "").strip()
    blocks = result.get("line_blocks") or []
    if blocks:
        lines = [str(b.get("text", "")).strip() for b in blocks]
        return "\n".join(l for l in lines if l)
    words = result.get("word_data") or []
    if words:
        return " ".join(str(w.get("word", "")).strip() for w in words).strip()
    return str(result.get("text", "") or "").strip()


def main() -> int:
    # Keep a single event loop: LensAPI's HTTP client binds to the initial loop.
    # Calling asyncio.run() per request would close the loop and fail on the second call.
    loop = asyncio.new_event_loop()
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            continue

        rid = request.get("id")
        cmd = request.get("cmd", "ocr")

        if cmd == "quit":
            break

        try:
            if cmd == "ping":
                _get_api()
                _respond({"id": rid, "ok": True, "text": ""})
                continue

            api = _get_api()
            result = loop.run_until_complete(api.process_image(
                request["path"],
                ocr_language=request.get("lang") or None,
                output_format="lines",
            ))
            _respond({"id": rid, "ok": True, "text": _extract_text(result)})
        except Exception as exc:  # Return errors without terminating the worker process.
            _respond({"id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
