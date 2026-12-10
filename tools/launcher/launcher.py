"""QiroOCR Python fallback launcher: opens the app inside venv-gpu without a console window.

Keeps running while the application is open so Task Manager and the taskbar identify it as QiroOCR.
UI language is configured inside Settings.
"""
import ctypes
import os
import subprocess
import sys
from pathlib import Path


def message(text, title="QiroOCR"):
    ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)


def main():
    exe = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve()
    root = exe.parent
    candidates = [root, root.parent]
    app = next((c for c in candidates if (c / "venv-gpu" / "Scripts" / "pythonw.exe").exists()
                and (c / "src" / "qiroocr").exists()), None)
    if app is None:
        message("Could not find QiroOCR directory (venv-gpu and src).\n"
                "Place this executable inside the QiroOCR installation folder.")
        return 1
    env = dict(os.environ, PYTHONPATH=str(app / "src"), PYTHONUTF8="1")
    args = [str(app / "venv-gpu" / "Scripts" / "pythonw.exe"), "-m", "qiroocr", *sys.argv[1:]]
    proc = subprocess.Popen(args, cwd=str(app), env=env, creationflags=0x08000000)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
