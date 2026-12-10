"""Record failures that would otherwise close the application silently.

When launched with ``pythonw.exe`` there is no console, so tracebacks are lost,
and Qt aborts if an uncaught Python exception escapes a slot (appearing on
Windows as exception ``0xc0000409`` in ``Qt6Core.dll``).

Three safety nets are installed here:

* ``sys.excepthook`` — flush main-thread exceptions immediately to ``crash.log``.
* ``threading.excepthook`` — record failures in worker threads.
* ``faulthandler`` — capture native segfaults (OpenCV, Paddle, Qt) with no Python traceback.
"""
from __future__ import annotations

import datetime
import faulthandler
import sys
import threading
import traceback
from pathlib import Path

from qiroocr.config import APP_ROOT

LOG_PATH = APP_ROOT / "crash.log"
_MAX_BYTES = 512 * 1024        # Limit log growth.

_installed = False
_fault_file = None


def install() -> None:
    """Install the hooks once; safe to call from startup and tests."""
    global _installed, _fault_file
    if _installed:
        return
    _installed = True

    _rotate()
    try:
        # Keep the file open for faulthandler when the interpreter cannot open files.
        _fault_file = LOG_PATH.open("a", encoding="utf-8", errors="replace")
        faulthandler.enable(file=_fault_file, all_threads=True)
    except OSError:
        _fault_file = None

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


def write(title: str, detail: str) -> None:
    """Append a log entry without propagating errors."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = f"\n{'=' * 72}\n[{stamp}] {title}\n{'-' * 72}\n{detail.rstrip()}\n"
    try:
        with LOG_PATH.open("a", encoding="utf-8", errors="replace") as f:
            f.write(block)
            f.flush()
    except OSError:
        pass
    # Also write to stderr for debug console runs.
    try:
        sys.stderr.write(block)
        sys.stderr.flush()
    except (OSError, ValueError, AttributeError):
        pass


def _excepthook(exc_type, exc_value, tb) -> None:
    write("Uncaught exception (main thread)",
          "".join(traceback.format_exception(exc_type, exc_value, tb)))


def _thread_excepthook(args) -> None:
    name = getattr(args.thread, "name", "?")
    write(f"Uncaught exception (thread \"{name}\")",
          "".join(traceback.format_exception(args.exc_type, args.exc_value,
                                             args.exc_traceback)))


def _rotate() -> None:
    try:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > _MAX_BYTES:
            LOG_PATH.replace(LOG_PATH.with_suffix(".log.old"))
    except OSError:
        pass


def guard(func):
    """Log slot errors without letting Qt abort and lose the active session."""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:                          # noqa: BLE001 - Catching all errors is intentional.
            write(f"Error in {func.__qualname__}", traceback.format_exc())
            _notify(func.__qualname__)
            return None

    wrapper.__name__ = getattr(func, "__name__", "wrapper")
    wrapper.__qualname__ = getattr(func, "__qualname__", "wrapper")
    wrapper.__doc__ = func.__doc__
    return wrapper


def _notify(where: str) -> None:
    """Show a warning if a window exists, without propagating warning errors."""
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        from qiroocr.i18n import tr, trf

        if QApplication.instance() is None:
            return
        QMessageBox.warning(
            None,
            tr("Internal error"),
            trf(
                "Something went wrong in \"{}\", but the app is still open and your "
                "results are safe.\n\nDetails are in:\n{}\n\nIf possible, share this log "
                "file so it can be fixed.",
                where,
                LOG_PATH,
            ),
        )
    except Exception:                              # noqa: BLE001
        pass
