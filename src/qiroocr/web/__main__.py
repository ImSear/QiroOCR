"""Entry point for `python -m qiroocr.web`."""
from __future__ import annotations

from qiroocr.web.server import main

if __name__ == "__main__":
    raise SystemExit(main())
