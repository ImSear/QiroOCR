"""Read and write Aegisub V4+ style catalogs."""
from __future__ import annotations

import os
from pathlib import Path

from qiroocr.models import StyleSpec, ass_color_to_hex

CATALOG_SUFFIX = ".sty"


def catalog_dir() -> Path:
    """Return the Aegisub catalog directory (``%APPDATA%\\Aegisub\\catalog``)."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Aegisub" / "catalog"
    return Path.home() / "AppData" / "Roaming" / "Aegisub" / "catalog"


def list_catalogs(directory: Path | None = None) -> list[Path]:
    """List available catalogs sorted by name."""
    folder = Path(directory) if directory else catalog_dir()
    try:
        return sorted(folder.glob(f"*{CATALOG_SUFFIX}"), key=lambda p: p.stem.lower())
    except OSError:
        return []


def read_catalog(path: Path) -> list[StyleSpec]:
    """Read styles from a ``.sty`` or ``.ass`` file, skipping non-style lines."""
    try:
        # utf-8-sig accepts both the BOM used by Aegisub and plain UTF-8.
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []

    styles: list[StyleSpec] = []
    for line in text.splitlines():
        style = parse_style_line(line)
        if style is not None:
            styles.append(style)
    return styles


def write_catalog(path: Path, styles: list[StyleSpec]) -> None:
    """Write styles in Aegisub catalog format."""
    path = Path(path)
    if path.suffix.lower() != CATALOG_SUFFIX:
        path = path.with_suffix(CATALOG_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(s.ass_line() for s in styles)
    path.write_text(body + "\n", encoding="utf-8-sig")


def parse_style_line(line: str) -> StyleSpec | None:
    """Parse an ASS ``Style:`` line into a ``StyleSpec``, or return ``None``."""
    line = line.strip().lstrip("\ufeff")
    if not line.lower().startswith("style:"):
        return None

    body = line.split(":", 1)[1].strip()
    # Style names may contain spaces but not commas.
    parts = [p.strip() for p in body.split(",")]
    if len(parts) < 23:
        # Older V4 styles have fewer fields; fill missing fields with defaults.
        parts += [""] * (23 - len(parts))

    style = StyleSpec()
    style.name = parts[0] or "Style"
    style.font = parts[1] or "Arial"
    style.size = _int(parts[2], 60)

    style.primary, style.primary_alpha = ass_color_to_hex(parts[3])
    style.secondary, style.secondary_alpha = ass_color_to_hex(parts[4])
    style.outline_color, style.outline_alpha = ass_color_to_hex(parts[5])
    style.back_color, style.back_alpha = ass_color_to_hex(parts[6])

    style.bold = _flag(parts[7])
    style.italic = _flag(parts[8])
    style.underline = _flag(parts[9])
    style.strikeout = _flag(parts[10])
    style.scale_x = _float(parts[11], 100.0)
    style.scale_y = _float(parts[12], 100.0)
    style.spacing = _float(parts[13], 0.0)
    style.angle = _float(parts[14], 0.0)
    style.border_style = _int(parts[15], 1)
    style.outline = _float(parts[16], 2.0)
    style.shadow = _float(parts[17], 0.0)
    alignment = _int(parts[18], 2)
    style.alignment = alignment if 1 <= alignment <= 9 else 2
    style.margin_l = _int(parts[19], 10)
    style.margin_r = _int(parts[20], 10)
    style.margin_v = _int(parts[21], 10)
    style.encoding = _int(parts[22], 1)
    return style


def styles_from_ass(path: Path) -> list[StyleSpec]:
    """Read styles from any ``.ass`` file, not just catalogs."""
    return read_catalog(path)


# ── Tolerant conversions ─────────────────────────────────────────────────────
def _int(value: str, default: int) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return default


def _float(value: str, default: float) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _flag(value: str) -> bool:
    """ASS booleans use 0 / -1 (and some files also use 1)."""
    return _int(value, 0) != 0
