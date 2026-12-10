"""Entry point: launch the GUI by default or use ``--cli`` for headless mode."""
from __future__ import annotations

import os
import sys


APP_ID = "QiroOCR.App"


def set_taskbar_identity(window) -> bool:
    """Tell Windows how to relaunch the app from its taskbar button.

    The window is drawn by ``pythonw.exe``; without this, pinning the button stores that
    program (and the Python icon). With these properties it stores ``QiroOCR.exe`` and its logo.
    Returns ``False`` when it does not apply (other platform, or no ``QiroOCR.exe`` next to ``src``).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from pathlib import Path

        exe = Path(__file__).resolve().parents[2] / "QiroOCR.exe"
        if not exe.exists():
            return False

        class GUID(ctypes.Structure):
            _fields_ = [
                ("a", ctypes.c_ulong),
                ("b", ctypes.c_ushort),
                ("c", ctypes.c_ushort),
                ("d", ctypes.c_ubyte * 8),
            ]

        class PropertyKey(ctypes.Structure):
            _fields_ = [("fmtid", GUID), ("pid", ctypes.c_ulong)]

        class PropVariant(ctypes.Structure):
            _fields_ = [
                ("vt", ctypes.c_ushort),
                ("r1", ctypes.c_ushort),
                ("r2", ctypes.c_ushort),
                ("r3", ctypes.c_ushort),
                ("ptr", ctypes.c_void_p),
                ("pad", ctypes.c_void_p),
            ]

        def guid(text: str) -> GUID:
            g = GUID()
            ctypes.windll.ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
            return g

        shell32 = ctypes.windll.shell32
        shell32.SHGetPropertyStoreForWindow.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        store = ctypes.c_void_p()
        iid = guid("{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}")  # IPropertyStore
        hr = shell32.SHGetPropertyStoreForWindow(
            ctypes.c_void_p(int(window.winId())), ctypes.byref(iid), ctypes.byref(store)
        )
        if hr != 0 or not store.value:
            return False
        vtable = ctypes.cast(store, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        set_value = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(PropertyKey),
            ctypes.POINTER(PropVariant),
        )(vtable[6])
        commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[7])
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
        fmt = guid("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}")  # System.AppUserModel
        values = ((5, APP_ID), (2, f'"{exe}"'), (3, f"{exe},0"), (4, "QiroOCR"))
        try:
            for pid, text in values:
                buffer = ctypes.create_unicode_buffer(text)
                pv = PropVariant(
                    31, 0, 0, 0, ctypes.cast(buffer, ctypes.c_void_p).value, 0
                )  # VT_LPWSTR
                set_value(store, ctypes.byref(PropertyKey(fmt, pid)), ctypes.byref(pv))
            return commit(store) == 0
        finally:
            release(store)
    except Exception:
        return False


def main() -> None:
    # pythonw.exe has no console; libraries may crash when stdout or stderr is None.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass

    # Log exceptions before Qt slots can abort the process.
    from qiroocr import crashlog

    crashlog.install()

    if "--cli" in sys.argv:
        from qiroocr.cli import run_cli

        sys.exit(run_cli([a for a in sys.argv[1:] if a != "--cli"]))

    # Saved ui.language takes precedence over --lang or VSE_LANG.
    lang = None
    if "--lang" in sys.argv:
        i = sys.argv.index("--lang")
        if i + 1 < len(sys.argv):
            lang = sys.argv[i + 1]
            del sys.argv[i : i + 2]
    from qiroocr import i18n

    i18n.install(lang)

    from pathlib import Path
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from qiroocr import __version__
    from qiroocr.theme import ensure_app_stylesheet

    app = QApplication(sys.argv)
    app.setApplicationName("QiroOCR")
    app.setApplicationVersion(__version__)
    ensure_app_stylesheet()
    icon = Path(__file__).with_name("assets") / "qiroocr.ico"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))

    # Multiple episodes in tabs with a production queue (workspace.py); --single opens one episode.
    if "--single" in sys.argv:
        sys.argv.remove("--single")
        from qiroocr.main_window import MainWindow

        window = MainWindow()
    else:
        from qiroocr.workspace import Workspace

        window = Workspace()
    window.show()
    set_taskbar_identity(window)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
