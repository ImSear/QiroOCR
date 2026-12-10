"""Store API keys encrypted with Windows DPAPI for the current Windows user.

Keys live in ``%LOCALAPPDATA%\\QiroOCR\\secrets\\<name>.bin``, outside the application
and config, so they are not included when the app, settings, or a session is copied.

From a terminal (the key is not echoed or saved in shell history):
    python -m qiroocr.secret_store gemini
"""
from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> _Blob:
    buf = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))


def _crypt(data: bytes, protect: bool) -> bytes:
    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    out = _Blob()
    entropy = _blob(b"QiroOCR")
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # 0x1 = CRYPTPROTECT_UI_FORBIDDEN
    if protect:
        ok = fn(
            ctypes.byref(_blob(data)),
            "QiroOCR",
            ctypes.byref(entropy),
            None,
            None,
            0x1,
            ctypes.byref(out),
        )
    else:
        ok = fn(
            ctypes.byref(_blob(data)),
            None,
            ctypes.byref(entropy),
            None,
            None,
            0x1,
            ctypes.byref(out),
        )
    if not ok:
        raise OSError(ctypes.WinError())
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def _path(name: str) -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "QiroOCR" / "secrets" / f"{name}.bin"


def available() -> bool:
    return sys.platform == "win32"


def save_secret(name: str, value: str) -> None:
    """Store the named key, or delete it if the value is empty."""
    path = _path(name)
    if not value:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_crypt(value.encode("utf-8"), True))


def load_secret(name: str) -> str:
    path = _path(name)
    if not available() or not path.exists():
        return ""
    try:
        return _crypt(path.read_bytes(), False).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def has_secret(name: str) -> bool:
    return _path(name).exists()


if __name__ == "__main__":
    import getpass

    which = sys.argv[1] if len(sys.argv) > 1 else "gemini"
    value = getpass.getpass(
        f"Paste the {which} key (it will not be shown) and press Enter; leave empty to delete it: "
    ).strip()
    save_secret(which, value)
    print("Key saved encrypted in" if value else "Key removed from", _path(which))
