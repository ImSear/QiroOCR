"""English-first runtime translation helper for QiroOCR.

The codebase writes all source strings directly in English (``SOURCE_LANG = "en"``).
When another supported language (for example ``"es"``) is active, UI call sites
translate strings explicitly with ``tr()`` and ``trf()``. No Qt methods are wrapped
or monkey-patched.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve().parent

SOURCE_LANG = "en"
SUPPORTED = ("en", "es")
LABELS = {
    "en": "English",
    "es": "Español",
}

_LANG = SOURCE_LANG
_EXACT: dict[str, str] = {}
_TEMPLATES: list[tuple[re.Pattern[str], str, int]] = []

_EXCEPTION_PREFIX = re.compile(
    r"^([A-Z][A-Za-z]*(?:Error|Exception|Unavailable|Cancelled)): (.*)$",
    re.S,
)
_SEPARATORS = ("  ·  ", " · ", "\n", " — ", ": ", ", ")


def available_languages() -> list[tuple[str, str]]:
    """Return ``[(code, label), ...]`` with English first."""
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for code in SUPPORTED:
        if code == SOURCE_LANG or (_HERE / f"{code}.json").is_file():
            items.append((code, LABELS.get(code, code)))
            seen.add(code)
    for path in sorted(_HERE.glob("*.json")):
        code = path.stem.lower()
        if code in seen or not re.fullmatch(r"[a-z]{2,3}(?:-[a-z0-9]+)?", code):
            continue
        items.append((code, LABELS.get(code, code.upper())))
        seen.add(code)
    return items


def language() -> str:
    """Return the active UI language code (e.g. ``'en'`` or ``'es'``)."""
    return _LANG


@lru_cache(maxsize=64)
def _compile(key: str) -> re.Pattern[str]:
    parts = key.split("{}")
    body = r"(.+?)".join(re.escape(part) for part in parts)
    return re.compile(f"^{body}$", re.S)


def load(lang: str) -> None:
    """Load the translation catalog for ``lang`` (no-op for English)."""
    global _LANG, _EXACT, _TEMPLATES
    code = (lang or SOURCE_LANG).strip().lower()
    if code not in SUPPORTED and not (_HERE / f"{code}.json").is_file():
        code = SOURCE_LANG
    _LANG = code
    _EXACT = {}
    _TEMPLATES = []
    if code == SOURCE_LANG:
        return

    path = _HERE / f"{code}.json"
    if not path.is_file():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    if not isinstance(raw, dict):
        return

    exact: dict[str, str] = {}
    templates: list[tuple[re.Pattern[str], str, int]] = []
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str) or not k:
            continue
        if "{}" in k:
            templates.append((_compile(k), v, -len(k)))
        else:
            exact[k] = v
    templates.sort(key=lambda item: item[2])
    _EXACT = exact
    _TEMPLATES = templates


def _apply_template(text: str) -> str | None:
    for pattern, template, _ in _TEMPLATES:
        match = pattern.match(text)
        if not match:
            continue
        groups = [tr(g) if g != text else g for g in match.groups()]
        try:
            return template.format(*groups)
        except Exception:  # noqa: BLE001
            return template
    return None


def _translate_parts(text: str) -> str:
    for sep in _SEPARATORS:
        if sep in text:
            parts = text.split(sep)
            if 1 < len(parts) <= 12:
                translated = [tr(p) for p in parts]
                if any(new != old for new, old in zip(translated, parts)):
                    return sep.join(translated)
    return text


def tr(text: str) -> str:
    """Translate ``text`` from English to the active language, if loaded."""
    if not isinstance(text, str) or not text or _LANG == SOURCE_LANG:
        return text
    if not _EXACT and not _TEMPLATES:
        return text

    direct = _EXACT.get(text)
    if direct is not None:
        return direct

    prefixed = _EXCEPTION_PREFIX.match(text)
    if prefixed:
        prefix, rest = prefixed.group(1), prefixed.group(2)
        translated_rest = tr(rest)
        if translated_rest != rest:
            return f"{prefix}: {translated_rest}"

    leading = text[: len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()) :]
    core = text.strip()
    if core and core != text:
        inner = _EXACT.get(core) or _apply_template(core)
        if inner is not None:
            return f"{leading}{inner}{trailing}"

    templated = _apply_template(text)
    if templated is not None:
        return templated

    return _translate_parts(text)


def trf(template: str, *args: object, **kwargs: object) -> str:
    """Translate ``template`` first, then apply ``.format(*args, **kwargs)``."""
    translated = tr(template)
    try:
        return translated.format(*args, **kwargs)
    except Exception:  # noqa: BLE001
        try:
            return template.format(*args, **kwargs)
        except Exception:  # noqa: BLE001
            return translated


def saved_language() -> str | None:
    """Read the persisted ``ui.language`` setting without loading full config."""
    root = _HERE.parent.parent.parent
    candidates = []
    env_cfg = os.environ.get("QIROOCR_CONFIG")
    if env_cfg:
        candidates.append(Path(env_cfg))
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "config.json")
    candidates.append(root / "config.json")
    for cfg_path in candidates:
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        ui = data.get("ui") if isinstance(data, dict) else None
        lang = ui.get("language") if isinstance(ui, dict) else None
        if isinstance(lang, str) and lang.strip():
            return lang.strip().lower()
    return None


def install(lang: str | None = None) -> str:
    """Activate UI translations according to ``lang``, saved config, or ``en``."""
    chosen = (lang or saved_language() or SOURCE_LANG).strip().lower()
    load(chosen)
    return language()


def relaunch() -> None:
    """Launch a fresh QiroOCR instance and quit the current Qt event loop."""
    launcher = os.environ.get("QIROOCR_LAUNCHER", "").strip()
    if launcher and Path(launcher).is_file():
        cmd = [launcher] + sys.argv[1:]
    elif getattr(sys, "frozen", False):
        cmd = [sys.executable] + sys.argv[1:]
    else:
        cmd = [sys.executable, "-m", "qiroocr.app"] + sys.argv[1:]

    creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(cmd, close_fds=True, creationflags=creationflags)
    except Exception:  # noqa: BLE001
        return

    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            app.quit()
    except Exception:  # noqa: BLE001
        pass
