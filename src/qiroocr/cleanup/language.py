"""Check whether OCR text matches the expected writing system.

OCR occasionally returns stray Latin junk (``V``, ``Il``, ``a``) inside a Chinese
subtitle from edge crops, flashes, or partial characters. These are detected by checking
which script the letters belong to.

Digits, whitespace, and punctuation are neutral (for example, numbers in Chinese
subtitles are allowed). Only letter characters are inspected to compute the fraction
outside the expected writing system, using local Unicode ranges with no extra
dependencies.
"""
from __future__ import annotations

import unicodedata

from qiroocr.i18n import tr, trf

# ── Script ranges ────────────────────────────────────────────────────────────
_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "cjk": (
        (0x3400, 0x4DBF),    # extension A
        (0x4E00, 0x9FFF),    # common ideographs
        (0xF900, 0xFAFF),    # compatibility ideographs
        (0x20000, 0x2FA1F),  # extensions B-F
    ),
    "kana": (
        (0x3040, 0x309F),    # hiragana
        (0x30A0, 0x30FF),    # katakana
        (0x31F0, 0x31FF),    # phonetic katakana
    ),
    "hangul": (
        (0x1100, 0x11FF),    # jamo
        (0x3130, 0x318F),    # compatibility jamo
        (0xAC00, 0xD7AF),    # syllables
    ),
    "latin": (
        (0x0041, 0x005A), (0x0061, 0x007A),   # A-Z a-z
        (0x00AA, 0x00AA), (0x00BA, 0x00BA),   # feminine/masculine ordinals
        (0x00C0, 0x024F),                      # accented letters and extensions
        (0x1E00, 0x1EFF),                      # Latin Extended Additional
    ),
    "cyrillic": ((0x0400, 0x04FF), (0x0500, 0x052F)),
    "greek": ((0x0370, 0x03FF),),
}

# Scripts considered native to each OCR language.
PROFILES: dict[str, frozenset[str]] = {
    "ch": frozenset({"cjk"}),
    "zh": frozenset({"cjk"}),
    "chinese": frozenset({"cjk"}),
    "chinese_cht": frozenset({"cjk"}),
    "japan": frozenset({"cjk", "kana"}),
    "ja": frozenset({"cjk", "kana"}),
    "korean": frozenset({"hangul", "cjk"}),
    "ko": frozenset({"hangul", "cjk"}),
    "en": frozenset({"latin"}),
    "english": frozenset({"latin"}),
    "es": frozenset({"latin"}),
    "es_es": frozenset({"latin"}),
    "es-es": frozenset({"latin"}),
    "es-419": frozenset({"latin"}),
    "es_419": frozenset({"latin"}),
    "spa": frozenset({"latin"}),
    "spanish": frozenset({"latin"}),
    "latin": frozenset({"latin"}),
    "fr": frozenset({"latin"}),
    "french": frozenset({"latin"}),
    "german": frozenset({"latin"}),
    "de": frozenset({"latin"}),
    "it": frozenset({"latin"}),
    "pt": frozenset({"latin"}),
    "ru": frozenset({"cyrillic", "latin"}),
}
DEFAULT_PROFILE = frozenset({"latin"})

_SPANISH_MARKERS = frozenset("áéíóúüñÁÉÍÓÚÜÑ¿¡ªº")


def has_spanish_markers(text: str | None) -> bool:
    """Return True if the text contains Spanish diacritics, inverted punctuation, or ordinals."""
    return bool(text) and any(c in _SPANISH_MARKERS for c in text)

# Full-width CJK punctuation is not a letter and is neutral; keep it tracked separately
# so it is not confused with unusual symbols.
_CJK_PUNCT = ((0x3000, 0x303F), (0xFF00, 0xFF0F), (0xFF1A, 0xFF20), (0xFF3B, 0xFF40),
              (0xFF5B, 0xFF65))


def profile_for(lang: str | None) -> frozenset[str]:
    """Return expected scripts for a PaddleOCR language code."""
    return PROFILES.get((lang or "").strip().lower(), DEFAULT_PROFILE)


def expected_language(cfg) -> str:
    """Return the language against which results are compared.

    Uses the manually set Extra tab language, or the OCR language when set to ``auto``.
    """
    forced = (cfg.cleanup.get("expected_language") or "auto").strip().lower()
    if forced and forced != "auto":
        return forced
    return (cfg.globals.get("lang") or "ch").strip().lower()


def profile_of(cfg) -> frozenset[str]:
    """Return the expected script profile for the current configuration."""
    return profile_for(expected_language(cfg))


def threshold_of(cfg) -> float:
    return float(cfg.cleanup.get("foreign_ratio", 0.34))


def profile_label(lang: str | None) -> str:
    """Return a readable name of expected scripts for UI messages."""
    scripts = profile_for(lang)
    names = {
        "cjk": tr("Chinese characters"),
        "kana": tr("kana"),
        "hangul": tr("hangul"),
        "latin": tr("Latin alphabet"),
        "cyrillic": tr("Cyrillic"),
        "greek": tr("Greek"),
    }
    return tr(" or ").join(names.get(s, s) for s in sorted(scripts))


def script_of(char: str) -> str | None:
    """Return the script of a character, or None for digits, punctuation, or whitespace."""
    code = ord(char)
    category = unicodedata.category(char)
    # Only letters count; digits and punctuation are neutral.
    if not category.startswith("L"):
        return None
    for name, ranges in _RANGES.items():
        for lo, hi in ranges:
            if lo <= code <= hi:
                return name
    return "other"


def is_neutral(char: str) -> bool:
    """Return True for digits, whitespace, and punctuation (neither for nor against)."""
    if char.isspace() or char.isdigit():
        return True
    code = ord(char)
    if any(lo <= code <= hi for lo, hi in _CJK_PUNCT):
        return True
    return not unicodedata.category(char).startswith("L")


def foreign_ratio(text: str, profile: frozenset[str]) -> float:
    """Return the fraction of letters outside the expected script (0..1).

    Returns 0.0 when there are no letters: digits-only or punctuation-only text does not
    indicate another language.
    """
    letters = [c for c in (text or "") if not is_neutral(c)]
    if not letters:
        return 0.0
    foreign = sum(1 for c in letters if script_of(c) not in profile)
    return foreign / len(letters)


def is_suspicious(text: str, profile: frozenset[str], threshold: float = 0.34) -> bool:
    """Return True when Lens should reread this line."""
    text = (text or "").strip()
    if not text:
        return False
    return foreign_ratio(text, profile) > threshold


def belongs(text: str, profile: frozenset[str], threshold: float = 0.34) -> bool:
    """Inverse of :func:`is_suspicious`, for readable conditions."""
    return not is_suspicious(text, profile, threshold)


def describe(text: str, profile: frozenset[str]) -> str:
    """Short explanation for the table tooltip."""
    ratio = foreign_ratio(text, profile)
    if ratio <= 0:
        return ""
    return trf("{}% of letters are not in the expected language", f"{ratio * 100:.0f}")
