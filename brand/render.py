"""Render brand SVGs to PNG (and the app ICO) with Qt, so no extra dependency is needed.

Usage (from the repository root):
    set PYTHONPATH=src
    venv-gpu\\Scripts\\python.exe brand\\render.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

HERE = Path(__file__).resolve().parent
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def render(svg: Path, size: int, width: int | None = None, background=None) -> QImage:
    renderer = QSvgRenderer(str(svg))
    box = renderer.viewBoxF()
    w = width or size
    h = round(w * box.height() / box.width()) if width else size
    image = QImage(w, h, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent if background is None else background)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    renderer.render(painter)
    painter.end()
    return image


def png_bytes(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(data)


def write_ico(path: Path, svg: Path) -> None:
    images = [(s, png_bytes(render(svg, s))) for s in ICON_SIZES]
    header = b"\x00\x00\x01\x00" + len(images).to_bytes(2, "little")
    offset = 6 + 16 * len(images)
    directory, payload = b"", b""
    for size, data in images:
        directory += bytes([size % 256, size % 256, 0, 0]) + (1).to_bytes(2, "little") + (32).to_bytes(2, "little")
        directory += len(data).to_bytes(4, "little") + offset.to_bytes(4, "little")
        payload += data
        offset += len(data)
    path.write_bytes(header + directory + payload)


def main() -> None:
    app = QGuiApplication(sys.argv[:1] + ["-platform", "offscreen"])
    out = HERE / "png"
    out.mkdir(exist_ok=True)
    mark = HERE / "qiro-mark.svg"
    for size in (16, 32, 64, 128, 256, 512, 1024):
        render(mark, size).save(str(out / f"qiro-mark-{size}.png"))
    write_ico(HERE / "qiroocr.ico", mark)
    for name in ("qiro-logo-horizontal", "qiro-logo-horizontal-light", "qiro-logo-stacked", "qiro-logo-stacked-light"):
        svg = HERE / f"{name}.svg"
        if svg.exists():
            render(svg, 0, width=1200).save(str(out / f"{name}.png"))
    print("rendered to", out)
    del app


if __name__ == "__main__":
    main()

