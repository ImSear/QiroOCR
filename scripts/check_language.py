#!/usr/bin/env python3
"""Report likely Spanish prose in source/docs/scripts/tools."""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AREAS = ("src", "tests", "scripts", "tools", "docs")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".ps1", ".bat", ".json"}
WORDS = re.compile(
    r"\b(?:el|los|las|una|uno|unos|unas|para|con|sin|que|por|como|cuando|donde|"
    r"este|esta|estos|estas|archivo|archivos|ventana|texto|selecciona|guardar|"
    r"configuración|idioma|líneas|línea|error al|no se|se puede)\b",
    re.IGNORECASE,
)
ACCENTS = re.compile(r"[áéíóúüñÁÉÍÓÚÜÑ¿¡]")


def files():
    for area in AREAS:
        directory = ROOT / area
        if directory.exists():
            yield from (p for p in directory.rglob("*") if p.is_file())
    yield from ROOT.glob("*.md")


def excluded(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    rel = path.relative_to(ROOT).as_posix()
    return (
        path == Path(__file__).resolve()
        or "__pycache__" in parts
        or "fixtures" in parts
        or "_backups" in parts
        or parts[:3] == ("tools", "installer", "build")
        or parts[:4] == ("tools", "launcher", "native", "target")
        or parts[:3] == ("src", "qiroocr", "assets")
        or parts[-2:] == ("i18n", "es.json")
        or rel
        in (
            "README.es.md",
            "README_GPU.es.md",
            "README_ONEJEV_LENS.es.md",
            "docs/GUIA.es.md",
            "src/qiroocr/i18n/GLOSSARY.md",
            "tests/test_multilang_es.py",
            "tests/test_legacy_sessions.py",
            "tests/test_compare_ass.py",
        )
    )


def _skip_token(path: Path, token_line: str, source_line: str, lineno: int, kind: str) -> bool:
    """Skip intentional Spanish-language support tables, i18n checks, and OCR fixtures."""
    name = path.name
    if name == "installer.py" and kind == "string":
        return True
    if '"Español"' in source_line and name in ("core.py", "settings_dialog.py", "test_installer_and_settings.py"):
        return True
    if name == "session.py" and lineno <= 110 and kind == "string":
        return True
    if name == "language.py" and "_SPANISH_MARKERS" in source_line:
        return True
    if name == "qiro_judge.py" and "áéíóú" in source_line:
        return True
    if name == "onnx_ocr.py" and (
        lineno <= 115
        or any(
            k in source_line
            for k in (
                "_ES_DOUBLE_PUNCT_RE",
                "_ES_LEADING_I_UPPER_RE",
                "_ES_LEADING_AMP_RE",
                "_ES_INTERROGATIVE_RE",
            )
        )
        or 534 <= lineno <= 555
        or any(w in token_line.lower() for w in ("español", "espanol", "latín", "francés", "alemán"))
    ):
        return True
    if name == "test_installer_and_settings.py" and "i18n_core.tr(" in source_line:
        return True
    if name in ("test_complete_speed_parity.py", "test_fast_parity.py", "test_precision_anti_merge_and_fp.py") and any(
        tok in source_line for tok in ("¿por qué", "&por qué", "¿Cómo", "estás?", "Papá", "Pero.", "¿Estás", "muérte", "Si está vivo")
    ):
        return True
    if name == "test_qiro_judge_and_ui_perf.py" and ("raw_err" in source_line or "operación" in source_line):
        return True
    return False


def scan(path: Path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (UnicodeError, OSError):
        return
    if path.suffix.lower() == ".py":
        raw_lines = text.splitlines()
        try:
            tree = ast.parse(text, filename=str(path))
            docstrings = set()
            for node in ast.walk(tree):
                if isinstance(
                    node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    body = node.body
                    if (
                        body
                        and isinstance(body[0], ast.Expr)
                        and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)
                    ):
                        value = body[0].value
                        docstrings.add((value.lineno, value.col_offset))
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            for token in tokens:
                if token.type not in (tokenize.COMMENT, tokenize.STRING):
                    continue
                for offset, line in enumerate(token.string.splitlines()):
                    if ACCENTS.search(line) or WORDS.search(line):
                        lineno = token.start[0] + offset
                        source_line = raw_lines[lineno - 1] if 1 <= lineno <= len(raw_lines) else ""
                        kind = (
                            "comment"
                            if token.type == tokenize.COMMENT
                            else ("docstring" if token.start in docstrings else "string")
                        )
                        if _skip_token(path, line, source_line, lineno, kind):
                            continue
                        yield lineno, kind
        except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
            print(f"{path.relative_to(ROOT)}: unable to tokenize: {exc}", file=sys.stderr)
    else:
        for number, line in enumerate(text.splitlines(), 1):
            if ("[Español](" in line or ">Español<" in line) and path.suffix.lower() == ".md":
                continue
            if ACCENTS.search(line) or WORDS.search(line):
                yield number, "text"


def main():
    counts = {kind: 0 for kind in ("comment", "docstring", "string", "text")}
    for path in sorted(files()):
        if path.suffix.lower() not in TEXT_SUFFIXES or excluded(path):
            continue
        for line, kind in scan(path):
            print(f"{path.relative_to(ROOT).as_posix()}:{line}: {kind}")
            counts[kind] += 1
    count = sum(counts.values())
    print(
        f"{count} potential findings (manual review required): "
        + ", ".join(f"{kind}={number}" for kind, number in counts.items())
    )
    return bool(count)


if __name__ == "__main__":
    sys.exit(main())
