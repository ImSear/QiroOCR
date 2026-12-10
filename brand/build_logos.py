"""Build the logo lock-ups (outlined wordmark, no font needed at view time).

The wordmark is "Qiro" + "OCR" in Inter (SIL Open Font License 1.1, https://rsms.me/inter/), converted to
SVG paths with Qt so the files render identically everywhere.

    venv-gpu\\Scripts\\python.exe brand\\build_logos.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QFontMetricsF, QGuiApplication, QPainterPath
from PySide6.QtGui import QPainterPath as P

HERE = Path(__file__).resolve().parent
FONT_FILES = {"semibold": r"C:\Windows\Fonts\Inter-SemiBold.ttf", "regular": r"C:\Windows\Fonts\Inter-Regular.ttf"}
INK = "#111113"
MARK = (HERE / "qiro-mark.svg").read_text(encoding="utf-8")
MARK_BODY = re.search(r"<svg[^>]*>(.*)</svg>", MARK, re.S).group(1)


def family(key: str) -> str:
    fid = QFontDatabase.addApplicationFont(FONT_FILES[key])
    if fid < 0:
        raise SystemExit(f"cannot load {FONT_FILES[key]}")
    return QFontDatabase.applicationFontFamilies(fid)[0]


def text_path(text: str, fam: str, style: str, px: float, spacing: float = 0.0):
    font = QFont(fam)
    font.setStyleName(style)
    font.setPixelSize(round(px))
    font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100 + spacing)
    path = QPainterPath()
    path.addText(0, 0, font, text)
    advance = QFontMetricsF(font).horizontalAdvance(text)
    return path, advance


def to_svg(path: QPainterPath, dx: float, dy: float) -> str:
    out, i, n = [], 0, path.elementCount()
    while i < n:
        e = path.elementAt(i)
        if e.type == P.ElementType.MoveToElement:
            out.append(f"M{e.x + dx:.2f} {e.y + dy:.2f}")
        elif e.type == P.ElementType.LineToElement:
            out.append(f"L{e.x + dx:.2f} {e.y + dy:.2f}")
        elif e.type == P.ElementType.CurveToElement:
            c1, c2 = path.elementAt(i + 1), path.elementAt(i + 2)
            out.append(f"C{e.x + dx:.2f} {e.y + dy:.2f} {c1.x + dx:.2f} {c1.y + dy:.2f} {c2.x + dx:.2f} {c2.y + dy:.2f}")
            i += 2
        i += 1
        if i < n and path.elementAt(i).type == P.ElementType.MoveToElement:
            out.append("Z")
    out.append("Z")
    return "".join(out)


def word(fill_qiro: str, x: float, baseline: float, px: float):
    semi, light = family("semibold"), family("regular")
    qiro, adv1 = text_path("Qiro", semi, "SemiBold", px, -2)
    ocr, adv2 = text_path("OCR", semi, "SemiBold", px, 4)
    gap = px * 0.06
    d1 = to_svg(qiro, x, baseline)
    d2 = to_svg(ocr, x + adv1 + gap, baseline)
    group = (f'<path d="{d1}" fill="{fill_qiro}"/>'
             f'<path d="{d2}" fill="url(#word)"/>')
    return group, adv1 + gap + adv2


GRAD = ('<linearGradient id="word" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#F0B429"/>'
        '<stop offset="1" stop-color="#F0B429"/></linearGradient>')


def horizontal(text_fill: str) -> str:
    height, mark = 320.0, 320.0
    px = 188.0
    group, width = word(text_fill, mark + 36, 232.0, px)
    total = mark + 36 + width + 8
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total:.0f} {height:.0f}" role="img" aria-label="QiroOCR">'
            f'<defs>{GRAD}</defs>'
            f'<g transform="scale({mark / 512:.5f})">{MARK_BODY}</g>{group}</svg>\n')


def stacked(text_fill: str) -> str:
    mark, px = 360.0, 150.0
    _, width = word(text_fill, 0, 0, px)
    total_w = max(mark, width) + 80
    group, _ = word(text_fill, (total_w - width) / 2, mark + 40 + px * 0.74, px)
    height = mark + 40 + px * 0.74 + 50
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w:.0f} {height:.0f}" role="img" aria-label="QiroOCR">'
            f'<defs>{GRAD}</defs>'
            f'<g transform="translate({(total_w - mark) / 2:.1f} 0) scale({mark / 512:.5f})">{MARK_BODY}</g>{group}</svg>\n')


def main() -> None:
    app = QGuiApplication(sys.argv[:1] + ["-platform", "offscreen"])
    (HERE / "qiro-logo-horizontal.svg").write_text(horizontal("#FFFFFF"), encoding="utf-8")
    (HERE / "qiro-logo-horizontal-light.svg").write_text(horizontal(INK), encoding="utf-8")
    (HERE / "qiro-logo-stacked.svg").write_text(stacked("#FFFFFF"), encoding="utf-8")
    (HERE / "qiro-logo-stacked-light.svg").write_text(stacked(INK), encoding="utf-8")
    print("logos written")
    del app


if __name__ == "__main__":
    main()
