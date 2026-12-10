"""Minimal Gemini REST API client (no external dependencies: urllib)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from qiroocr.i18n import tr, trf

API = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.8-flash"
# Settings dropdown suggestions; any other model name can also be entered.
MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-argon", "gemini-3.6-flash")
# If the selected model is overloaded (503), try the first fallback available on the account.
FALLBACKS = ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite")


class GeminiError(RuntimeError):
    def __init__(self, message, fatal=False, code=0):
        super().__init__(message)
        self.fatal = fatal          # Invalid key, missing model, etc.: retrying will not help.
        self.code = code            # 503/429/500: model may be overloaded; a fallback model may work.

    @property
    def overloaded(self) -> bool:
        return self.code in (429, 500, 503)


def resolve_key(cfg: dict) -> str:
    """Return the API key from the section config, GEMINI_API_KEY, or encrypted Settings storage."""
    key = str((cfg or {}).get("api_key") or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        from qiroocr.secret_store import load_secret
        key = load_secret("gemini").strip()
    return key


class GeminiClient:
    def __init__(self, cfg: dict, is_cancelled=None):
        self.api_key = resolve_key(cfg)
        if not self.api_key:
            raise GeminiError(tr("The Gemini API key is missing (Settings → Gemini)."), fatal=True)
        self.model = str(cfg.get("model") or DEFAULT_MODEL).strip().removeprefix("models/")
        self.api = str(cfg.get("endpoint") or os.environ.get("GEMINI_ENDPOINT") or API).rstrip("/")     # Compatible proxy or tests.
        self.timeout = float(cfg.get("timeout_s", 120))
        self.retries = int(cfg.get("retries", 6))
        # Total time cap per request (attempts and waits): without it, 7 attempts of 600 s took over an hour.
        self.max_call_s = float(cfg.get("max_call_s", 300))
        self.max_video_call_s = float(cfg.get("max_video_call_s", 900))
        self.abort = False                                  # Set when the caller abandons the phase (e.g. on timeout).
        self.fallback = bool(cfg.get("fallback", True))   # Try another Flash model if the current one stays overloaded.
        self.switched = ""                                 # Fallback model switched to (for the summary notice).
        self.resolution = str(cfg.get("video_resolution") or "")    # Optional mediaResolution.
        self.is_cancelled = is_cancelled
        self.calls = 0
        self.cached = 0
        self.tokens = 0
        self._lock = threading.Lock()           # Video segments and text batches run in parallel.
        root = Path(__file__).resolve().parents[3]
        self.cache = root / ".cache" / "gemini"
        self.cache.mkdir(parents=True, exist_ok=True)

    def _cancelled(self) -> bool:
        return self.abort or bool(self.is_cancelled and self.is_cancelled())

    def _request(self, url: str, body: dict | None = None, timeout: float | None = None,
                 limit: float | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        return self._send(url, data, {"Content-Type": "application/json"}, timeout, limit=limit)[0]

    def _send(self, url, data, headers, timeout=None, method=None, limit=None):
        """Return (json, headers). Retries 429/5xx/network errors; 400/401/403/404 are fatal.

        ``limit``: maximum seconds for the entire request (attempts and waits included)."""
        req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"),
                                     headers={"x-goog-api-key": self.api_key, **headers})
        delay = 5.0
        limit = float(limit or self.max_call_s)
        started = time.monotonic()
        last_code = 0                       # Last HTTP error: on timeout this still enables model fallback.
        for attempt in range(self.retries + 1):
            if self._cancelled():
                raise GeminiError("cancelled", fatal=True)
            left = limit - (time.monotonic() - started)
            if left <= 0:
                raise GeminiError(
                    trf("Gemini is taking too long to respond (over {} s)", f"{limit:.0f}"),
                    code=last_code,
                )
            wait = delay
            try:
                with urllib.request.urlopen(req, timeout=min(timeout or self.timeout, max(left, 5.0))) as resp:
                    body = resp.read().decode("utf-8")
                    return (json.loads(body) if body.strip() else {}), resp.headers
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace")
                detail, retry_s = raw, 0.0
                try:
                    err = json.loads(raw)["error"]
                    detail = err["message"]
                    for item in err.get("details") or []:    # 429 retryDelay example: "37s".
                        if "retryDelay" in item:
                            retry_s = float(str(item["retryDelay"]).rstrip("s") or 0)
                except (ValueError, KeyError, TypeError):
                    pass
                if exc.code == 429 and ("perday" in raw.lower().replace("_", "") or "per day" in raw.lower()):
                    raise GeminiError(
                        tr("Your Gemini key has reached its daily quota; try again tomorrow or check your plan at ai.dev/rate-limit."),
                        fatal=True,
                        code=429,
                    ) from exc
                last_code = exc.code
                detail = str(detail).split("\n")[0][:300]
                if exc.code in (400, 401, 403, 404):
                    raise GeminiError(f"Gemini {exc.code}: {detail}", fatal=True, code=exc.code) from exc
                if attempt == self.retries:
                    raise GeminiError(f"Gemini {exc.code}: {detail}", code=exc.code) from exc
                try:                    # Honor server-suggested wait delay.
                    wait = max(wait, min(120.0, retry_s or float(exc.headers.get("Retry-After") or 0)))
                except (TypeError, ValueError):
                    pass
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == self.retries:
                    raise GeminiError(trf("Gemini is not responding: {}", exc)) from exc
            if time.monotonic() - started + wait > limit:      # Another wait would exceed the request cap.
                raise GeminiError(
                    trf("Gemini is not responding (overloaded or offline; gave up after {} s)", f"{limit:.0f}"),
                    code=last_code,
                )
            end = time.monotonic() + wait       # Increasing backoff for 429 / 5xx / network errors.
            while time.monotonic() < end:
                if self._cancelled():
                    raise GeminiError("cancelled", fatal=True)
                time.sleep(0.5)
            delay = min(80.0, delay * 2)
        raise GeminiError(tr("Gemini is not responding"))

    def list_models(self) -> list[str]:
        """List account models supporting generateContent (also used to test the API key)."""
        out = self._request(f"{self.api}/models?pageSize=200")
        return sorted(m["name"].removeprefix("models/") for m in out.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", []))

    # ── Files (File API): video is uploaded once and reused for ~48 h ─────────────────────
    def _upload_base(self) -> str:
        if "/v1beta" in self.api:
            return self.api.replace("/v1beta", "/upload/v1beta", 1)
        return self.api + "/upload"

    def upload_file(self, path, mime: str, display_name: str) -> dict:
        """Single-shot resumable upload. Returns the ``file`` resource (name, uri, state, etc.)."""
        size = os.path.getsize(path)
        _, headers = self._send(f"{self._upload_base()}/files",
                                json.dumps({"file": {"display_name": display_name}}).encode(),
                                {"Content-Type": "application/json", "X-Goog-Upload-Protocol": "resumable",
                                 "X-Goog-Upload-Command": "start",
                                 "X-Goog-Upload-Header-Content-Length": str(size),
                                 "X-Goog-Upload-Header-Content-Type": mime})
        url = headers.get("X-Goog-Upload-URL") or headers.get("x-goog-upload-url")
        if not url:
            raise GeminiError(tr("Gemini did not return the video upload address"))
        with open(path, "rb") as f:
            data = f.read()
        out, _ = self._send(url, data, {"Content-Length": str(size), "X-Goog-Upload-Offset": "0",
                                        "X-Goog-Upload-Command": "upload, finalize"},
                            timeout=max(self.timeout, 60 + size / 200_000),
                            limit=max(900.0, 120 + size / 50_000))
        return out.get("file", out)

    def get_file(self, name: str) -> dict:
        return self._request(f"{self.api}/{name}")

    def wait_active(self, name: str, timeout_s: float = 900) -> dict:
        """Wait for Gemini to finish processing an uploaded video until state is ACTIVE."""
        end = time.monotonic() + timeout_s
        while True:
            info = self.get_file(name)
            state = info.get("state", "ACTIVE")
            if state == "ACTIVE":
                return info
            if state == "FAILED":
                raise GeminiError(trf("Gemini could not process the video: {}", info.get("error") or state))
            if time.monotonic() > end:
                raise GeminiError(tr("Gemini is taking too long to process the video"))
            for _ in range(5):
                if self._cancelled():
                    raise GeminiError("cancelled", fatal=True)
                time.sleep(1)

    # ── Generation ────────────────────────────────────────────────────────────────────────
    def generate(self, prompt: str, images: list[tuple[str, bytes]], schema: dict) -> object:
        """``images``: [(label, jpeg_bytes)]. Returns parsed JSON (with disk cache)."""
        parts = [{"text": prompt}]
        digest = hashlib.sha256((self.model + prompt + json.dumps(schema, sort_keys=True)).encode())
        for label, jpeg in images:
            parts.append({"text": label})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}})
            digest.update(label.encode())
            digest.update(jpeg)
        return self._generate(parts, schema, digest.hexdigest())

    def generate_video(self, prompt: str, file_uri: str, mime: str, video_key: str, schema: dict,
                       start_s: float | None = None, end_s: float | None = None, fps: float | None = None) -> object:
        """Query an uploaded video (``file_uri``), optionally restricted to a segment and ``fps``."""
        meta = {}
        if start_s is not None:
            meta["startOffset"] = f"{start_s:.3f}s"
        if end_s is not None:
            meta["endOffset"] = f"{end_s:.3f}s"
        if fps:
            meta["fps"] = float(fps)
        video = {"file_data": {"mime_type": mime, "file_uri": file_uri}}
        if meta:
            video["video_metadata"] = meta
        parts = [video, {"text": prompt}]
        key = json.dumps([self.model, prompt, schema, video_key, meta, self.resolution], sort_keys=True)
        return self._generate(parts, schema, hashlib.sha256(key.encode()).hexdigest(), timeout=max(self.timeout, 600),
                              limit=self.max_video_call_s)

    def _switch_model(self, failed: str) -> bool:
        """Switch once to another Flash model on the account when retries are exhausted.

        If another thread already switched models in the meantime, retry with the new model."""
        with self._lock:
            if self.model != failed:
                return True
            if not self.fallback or self.switched:
                return False
            try:
                available = self.list_models()
            except GeminiError:
                return False
            for name in FALLBACKS:
                if name != self.model and name in available:
                    self.switched, self.model = name, name
                    return True
            return False

    def _generate(self, parts, schema, digest: str, timeout: float | None = None,
                  limit: float | None = None) -> object:
        path = self.cache / (digest + ".json")
        if path.exists():
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
                with self._lock:
                    self.cached += 1
                return result
            except ValueError:
                pass
        config = {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema}
        if self.resolution:
            config["mediaResolution"] = self.resolution
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
        model = self.model
        try:
            out = self._request(f"{self.api}/models/{model}:generateContent", body, timeout, limit)
        except GeminiError as exc:
            if not (exc.overloaded and self._switch_model(model)):
                raise
            out = self._request(f"{self.api}/models/{self.model}:generateContent", body, timeout, limit)
        with self._lock:
            self.calls += 1
            self.tokens += int((out.get("usageMetadata") or {}).get("totalTokenCount") or 0)
        try:
            text = "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"])
            result = json.loads(text)
        except (KeyError, IndexError, ValueError) as exc:
            reason = (out.get("promptFeedback") or {}).get("blockReason") or \
                ((out.get("candidates") or [{}])[0].get("finishReason"))
            raise GeminiError(trf("Invalid Gemini response ({})", reason or exc)) from exc
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result
