"""Google Lens worker for mosaic mode, running inside venv-lens.

Similar to qiroocr/lens/worker_script.py, but returns each line with its bounding box
so mosaic text can be assigned to crops and non-dialogue text discarded.

    {"id": 1, "cmd": "lines", "path": "C:/…/mosaic.png", "lang": "zh"}
    {"id": 1, "ok": true, "lines": [{"text": "…", "cx": .5, "cy": .1, "w": .3, "h": .05}]}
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


def main() -> int:
    global _api
    loop = asyncio.new_event_loop()   # Single loop: the Lens HTTP client stays bound to it.
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            continue
        rid = request.get("id")
        cmd = request.get("cmd", "lines")
        if cmd == "quit":
            break
        try:
            if _api is None:
                from chrome_lens_py import LensAPI
                _api = LensAPI()
            if cmd == "ping":
                _respond({"id": rid, "ok": True})
                continue
            result = loop.run_until_complete(_api.process_image(request["path"], ocr_language=request.get("lang") or None,
                                                    output_format="lines"))
            lines = []
            for b in (result or {}).get("line_blocks") or []:
                g = b.get("geometry") or {}
                lines.append({"text": str(b.get("text", "")).strip(), "cx": g.get("center_x", 0),
                              "cy": g.get("center_y", 0), "w": g.get("width", 0), "h": g.get("height", 0)})
            _respond({"id": rid, "ok": True, "lines": lines})
        except Exception as exc:  # Keep the worker alive after request errors.
            _respond({"id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
