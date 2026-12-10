"""Gemini Decision (Gemini API, ``POST /v1beta/decisions``) as decision model.

Answers the same questions as OneJev (``noul`` and ``choice`` with probabilities) over images,
running on Google servers so no local GPU is needed (subtitle crops ARE sent to Google). Uses the
same key as Gemini review (Settings -> Gemini).

Free-tier limit (measured): 50,000 input tokens per minute per model; one image costs ~1,030-1,100
tokens regardless of dimensions. A shared rate limiter paces queries instead of hitting 429 errors.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

API = "https://generativelanguage.googleapis.com/v1beta"
MODEL = "gemini-decision-1"
TOKENS_PER_MINUTE = 47500        # free tier limit is 50,000; keep headroom
IMAGE_TOKENS = 1150              # average token cost per image (1,030-1,100) with margin
MAX_WAIT_S = 300.0               # max wait per query (rate limit + retries)


class GeminiDecisionError(RuntimeError):
    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal       # invalid key, daily quota exhausted...: do not retry


class GeminiDecisionCancelled(KeyboardInterrupt):
    """User canceled while waiting on rate limiting (handled alongside fast engine interrupts)."""


class _Limiter:
    """60 s sliding window tracking consumed input tokens, shared across worker threads."""

    def __init__(self):
        self.lock = threading.Lock()
        self.entries: list[list] = []          # [timestamp, tokens]

    def reserve(self, tokens: int, limit: int, cancelled=None) -> list:
        started = time.monotonic()
        while True:
            now = time.monotonic()
            with self.lock:
                self.entries = [e for e in self.entries if now - e[0] < 60.0]
                used = sum(e[1] for e in self.entries)
                if used + tokens <= limit or not self.entries:
                    entry = [now, tokens]
                    self.entries.append(entry)
                    return entry
                wait = max(0.2, 60.0 - (now - self.entries[0][0]))
            if cancelled and cancelled():
                raise GeminiDecisionCancelled()
            if now - started > MAX_WAIT_S:
                raise GeminiDecisionError("Gemini Decision: timed out waiting for per-minute token limit")
            time.sleep(min(wait, 0.5))

    def penalize(self, tokens: int) -> None:
        """After a 429: count the full window as spent to avoid retrying too soon."""
        with self.lock:
            self.entries.append([time.monotonic(), tokens])


_LIMITER = _Limiter()


def api_key() -> str:
    from qiroocr.gemini.client import resolve_key
    key = resolve_key({})
    if not key:
        raise GeminiDecisionError("Missing Gemini API key (Settings -> Gemini).", fatal=True)
    return key


def _data_uris(body: dict) -> list[str]:
    return [m["data"] for m in body.get("media") or []] or list(body.get("images") or [])


def to_request(body: dict, model: str = MODEL) -> dict:
    """Convert a OneJev (``media``) or System One (``images``) payload into a ``decisions.create`` body."""
    parts = [{"type": "text", "text": str((body.get("state") or {}).get("task") or "")}]
    for uri in _data_uris(body):
        mime = uri[5:uri.index(";")] if uri.startswith("data:") and ";" in uri else "image/png"
        parts.append({"type": "image", "data": uri.split(",", 1)[1] if "," in uri else uri, "mime_type": mime})
    return {"model": model, "input": parts, "questions": body["questions"]}


def _estimate(request: dict) -> int:
    images = sum(1 for p in request["input"] if p.get("type") == "image")
    return images * IMAGE_TOKENS + len(json.dumps(request["questions"], ensure_ascii=False)) // 3 + 60


def ping(model: str = MODEL, timeout: float = 15.0) -> str:
    """Verify the API key and model availability; return the resolved model name."""
    key = api_key()
    req = urllib.request.Request(f"{API}/models/{model}", headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r).get("name", model).removeprefix("models/")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        if exc.code in (400, 401, 403):
            raise GeminiDecisionError(f"Gemini {exc.code}: invalid API key or no access to {model}. {detail}", fatal=True) from exc
        if exc.code == 404:
            raise GeminiDecisionError(f"Your Gemini account does not have model {model}", fatal=True) from exc
        raise GeminiDecisionError(f"Gemini {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GeminiDecisionError(f"Gemini not responding: {exc}") from exc


def call(body: dict, model: str = MODEL, tokens_per_minute: int = TOKENS_PER_MINUTE,
         timeout: float = 60.0, is_cancelled=None) -> dict:
    """Execute one decision query; returns ``{"answers": ..., "usage": ...}`` like /v1/systemone."""
    key = api_key()
    request = to_request(body, model)
    data = json.dumps(request, ensure_ascii=False).encode("utf-8")
    estimate = _estimate(request)
    started = time.monotonic()
    last = ""
    for attempt in range(6):
        entry = _LIMITER.reserve(estimate, int(tokens_per_minute), is_cancelled)
        req = urllib.request.Request(f"{API}/decisions", data=data, method="POST",
                                     headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        wait = 2.0 * (attempt + 1)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            used = (out.get("usage") or {}).get("total_input_tokens")
            if used:
                entry[1] = int(used)          # replace estimate with actual token usage
            return out
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            low = raw.lower()
            if exc.code == 429 and ("per day" in low or "perday" in low.replace("_", "")):
                raise GeminiDecisionError("Daily Gemini Decision quota exceeded for your API key; try again "
                                          "tomorrow or check your plan at ai.dev/rate-limit.", fatal=True) from exc
            last = f"Gemini {exc.code}: {raw[:200]}"
            if exc.code in (400, 401, 403, 404):
                raise GeminiDecisionError(last, fatal=True) from exc
            if exc.code == 429:
                _LIMITER.penalize(int(tokens_per_minute) // 4)
                try:
                    wait = max(wait, min(60.0, float(exc.headers.get("Retry-After") or 0)) + 1.0)
                except (TypeError, ValueError):
                    pass
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last = f"Gemini not responding: {exc}"
        if time.monotonic() - started + wait > MAX_WAIT_S:
            break
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if is_cancelled and is_cancelled():
                raise GeminiDecisionCancelled()
            time.sleep(0.25)
    raise GeminiDecisionError(last or "Gemini Decision not responding")
