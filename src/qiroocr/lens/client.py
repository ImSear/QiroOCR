"""Persistent Google Lens worker client.

Starts ``worker_script.py`` with the ``venv-lens`` interpreter once per extraction and
passes crops over stdin/stdout. A persistent worker avoids ~1 s Python startup overhead
per call and reuses the Lens HTTP session.
"""
from __future__ import annotations

import json
import hashlib
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from qiroocr.i18n import tr, trf

_WORKER = Path(__file__).resolve().parent / "worker_script.py"
# Avoid spawning a console window on Windows when launching the worker.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class LensUnavailable(RuntimeError):
    """Could not start or communicate with the Lens worker.

    ``retryable`` distinguishes transient failures (network outage, timeout, worker
    crash) from permanent configuration errors (missing ``venv-lens``).
    """

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class LensClient:
    def __init__(self, cfg) -> None:
        self._python = cfg.lens_python()
        self._timeout = float(cfg.lens.get("timeout_s", 60) or 60)
        self._retries = max(0, int(cfg.lens.get("retries", 2)))
        self._retry_delay = max(0, int(cfg.lens.get("retry_delay_ms", 1500))) / 1000.0
        self._proc: subprocess.Popen | None = None
        self._out: queue.Queue = queue.Queue()
        self._err: deque[str] = deque(maxlen=40)
        self._next_id = 0
        # Counters for the user-facing summary.
        self.cache_hits = 0
        self.cache_enabled = cfg.lens.get("cache_enabled",True)
        self.cache_dir = Path(__file__).resolve().parents[3] / ".cache/lens"
        self.retries_used = 0
        self.restarts = 0

    # ── Lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self._python.exists():
            raise LensUnavailable(
                trf('No Lens environment at "{}".\nRun setup_lens.bat to create it.', self._python),
                retryable=False,
            )
        try:
            proc = subprocess.Popen(
                [str(self._python), "-u", str(_WORKER)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                creationflags=_NO_WINDOW,
                cwd=str(_WORKER.parent),
            )
        except OSError as exc:
            raise LensUnavailable(trf("Could not launch the Lens worker: {}", exc)) from exc

        self._proc = proc
        # Use a fresh queue per process so stale sentinels or partial replies from a
        # previous worker cannot corrupt the first request of the new worker.
        self._out = queue.Queue()
        out_q = self._out
        threading.Thread(target=self._pump_stdout, args=(proc, out_q), daemon=True).start()
        threading.Thread(target=self._pump_stderr, args=(proc,), daemon=True).start()

    def _restart(self) -> None:
        """Kill and restart the worker to recover from hangs."""
        self.close()
        self.restarts += 1
        self.start()

    def _pump_stdout(self, proc: subprocess.Popen, out_q: queue.Queue) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            line = line.strip()
            if line:
                out_q.put(line)
        out_q.put(None)  # Process exited.

    def _pump_stderr(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            if line.strip():
                self._err.append(line.rstrip())

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        finally:
            if proc.poll() is None:
                proc.kill()

    def __enter__(self) -> "LensClient":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ── Requests ─────────────────────────────────────────────────────────────
    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        """Send one request and wait for its matching response."""
        self.start()
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise LensUnavailable(tr("The Lens worker is not active."))

        self._next_id += 1
        request_id = self._next_id
        payload = {**payload, "id": request_id}
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise LensUnavailable(trf("Lost connection to Lens: {}\n{}", exc, self._stderr()))

        limit = timeout or self._timeout
        deadline = time.monotonic() + limit
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LensUnavailable(trf("Lens did not respond within {} s.", f"{limit:.0f}"))
            try:
                line = self._out.get(timeout=remaining)
            except queue.Empty:
                raise LensUnavailable(trf("Lens did not respond within {} s.", f"{limit:.0f}")) from None
            if line is None:
                raise LensUnavailable(trf("The Lens worker stopped.\n{}", self._stderr()))

            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                raise LensUnavailable(trf("Unreadable Lens response: {}", line[:200])) from None

            # Ignore late replies from timed-out requests so we never associate text
            # with the wrong image.
            if response.get("id") not in (None, request_id):
                continue
            return response

    def _call(self, payload: dict, timeout: float | None = None) -> dict:
        """Retry ``_request``, restarting the worker between attempts."""
        attempts = 1 + self._retries
        last: LensUnavailable | None = None

        for attempt in range(1, attempts + 1):
            try:
                response = self._request(payload, timeout)
            except LensUnavailable as exc:
                last = exc
                if not exc.retryable or attempt == attempts:
                    raise
            else:
                if response.get("ok"):
                    return response
                # Lens service and network errors are also retried.
                last = LensUnavailable(response.get("error") or tr("Lens failed without details."))
                if attempt == attempts:
                    raise last

            self.retries_used += 1
            if self._retry_delay:
                # Increasing backoff to avoid aggravating an overloaded service.
                time.sleep(self._retry_delay * attempt)
            try:
                self._restart()
            except LensUnavailable:
                raise last from None

        raise last or LensUnavailable(tr("Lens failed without details."))

    def ping(self) -> None:
        """Verify that the environment exists and ``chrome_lens_py`` imports."""
        self._call({"cmd": "ping"}, timeout=90)

    def ocr(self, image_path: str | os.PathLike, lang: str | None = None) -> str:
        """Return text recognized by Lens in the image (empty string if none)."""
        image=Path(image_path)
        cached=None
        if self.cache_enabled and image.exists() and image.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".webp"):
            self.cache_dir.mkdir(parents=True,exist_ok=True)
            identity=json.dumps([str(self._python),lang,hashlib.sha256(_WORKER.read_bytes()).hexdigest()],sort_keys=True).encode()
            key=hashlib.sha256(image.read_bytes()+identity).hexdigest()
            cached=self.cache_dir/(key+".json")
            if cached.exists():
                try:
                    result=json.loads(cached.read_text(encoding="utf-8"))
                    if time.time()-result["saved_at"]<7*86400:
                        self.cache_hits+=1
                        return result["text"]
                except (ValueError,KeyError,OSError):pass
        response = self._call({"cmd": "ocr", "path": str(image_path), "lang": lang})
        text=response.get("text", "") or ""
        if cached:
            temp = cached.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                temp.write_text(json.dumps({"text":text,"saved_at":time.time()},ensure_ascii=False),encoding="utf-8")
                temp.replace(cached)
            except OSError:
                pass
            finally:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
        return text

    def _stderr(self) -> str:
        return "\n".join(list(self._err)[-6:])


def diagnose(cfg) -> tuple[bool, str]:
    """End-to-end test for the Settings "Test connection" button.

    Generates an image with known text, sends it to Lens, and verifies the response.
    """
    import tempfile

    import cv2
    import numpy as np

    python = cfg.lens_python()
    if not python.exists():
        return False, trf("Lens environment missing ({}). Run setup_lens.bat in the app folder.", python.name)

    img = np.full((120, 520, 3), 255, np.uint8)
    cv2.putText(img, "LENS TEST 12345", (24, 78), cv2.FONT_HERSHEY_SIMPLEX,
                1.6, (0, 0, 0), 4, cv2.LINE_AA)
    tmp = Path(tempfile.gettempdir()) / "vse_lens_test.png"
    cv2.imwrite(str(tmp), img)

    client = LensClient(cfg)
    try:
        client.ping()
        text = client.ocr(tmp, cfg.lens.get("ocr_language") or "en")
    except LensUnavailable as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        client.close()
        tmp.unlink(missing_ok=True)

    if not text.strip():
        return False, tr("Lens responded but read nothing in the test image.")
    return True, trf('Connection successful. Lens read: "{}"', text.strip()[:60])
