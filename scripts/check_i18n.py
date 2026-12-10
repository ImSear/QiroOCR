"""Audit static UI literals and tr()/trf() calls against the Spanish catalog."""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "src" / "qiroocr" / "i18n" / "es.json"
SCAN_DIRS = [ROOT / "src" / "qiroocr", ROOT / "src" / "qiroocr_fast"]
CONSTRUCTORS = {
    "QLabel",
    "QPushButton",
    "QCheckBox",
    "QRadioButton",
    "QToolButton",
    "QGroupBox",
    "QTableWidgetItem",
    "QListWidgetItem",
}
METHODS = {
    "setText",
    "setToolTip",
    "setWindowTitle",
    "setStatusTip",
    "setWhatsThis",
    "setTitle",
    "setPlaceholderText",
    "showMessage",
    "setTabText",
    "setTabToolTip",
    "setItemText",
    "setInformativeText",
    "setDetailedText",
    "setLabelText",
    "setIconText",
}
MULTI = {"addItems", "setHorizontalHeaderLabels", "setHeaderLabels"}
STATIC = {
    "information": (1, 2),
    "warning": (1, 2),
    "critical": (1, 2),
    "question": (1, 2),
    "about": (1, 2),
    "getOpenFileName": (1, 3),
    "getOpenFileNames": (1, 3),
    "getSaveFileName": (1, 3),
    "getExistingDirectory": (1, 3),
    "getText": (1, 2),
    "getInt": (1, 2),
    "getDouble": (1, 2),
    "getItem": (1, 2),
    "getMultiLineText": (1, 2),
}
POSITIONS = {
    "addTab": (1, 2),
    "insertTab": (2, 3),
    "addMenu": (0, 1),
    "addAction": (0, 1),
    "addSection": (0, 1),
    "addButton": (0,),
    "addRow": (0,),
    "insertRow": (1,),
    "QAction": (0, 1),
    "tr": (0,),
    "trf": (0,),
}


def template(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value.replace("{", "{{").replace("}", "}}")
            if isinstance(part, ast.Constant)
            else "{}"
            for part in node.values
        )
    return None


def candidates(node):
    value = template(node)
    if value is not None:
        yield value
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for item in node.elts:
            yield from candidates(item)
    elif isinstance(node, ast.IfExp):
        yield from candidates(node.body)
        yield from candidates(node.orelse)


def positions(call, name):
    if name in CONSTRUCTORS or name in METHODS or name in MULTI:
        return (0,)
    if name in STATIC:
        return STATIC[name]
    if name in ("addItem", "insertItem"):
        start = 1 if name == "insertItem" else 0
        if len(call.args) > start + 1:
            first = call.args[start]
            icon_like = (
                isinstance(first, ast.Call)
                and isinstance(first.func, ast.Name)
                and first.func.id in ("QIcon", "QPixmap")
            )
            return (start + 1,) if icon_like else (start,)
        if len(call.args) > start:
            return (start,)
        return ()
    if name == "drawText":
        return range(len(call.args))
    return POSITIONS.get(name, ())


def extract():
    found = defaultdict(set)
    all_literals = set()
    for scan_dir in SCAN_DIRS:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.py")):
            if "i18n" in path.parts or "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            for node in ast.walk(tree):
                value = template(node)
                if value is not None:
                    all_literals.add(value)
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = (
                    fn.id
                    if isinstance(fn, ast.Name)
                    else fn.attr
                    if isinstance(fn, ast.Attribute)
                    else ""
                )
                for index in positions(node, name):
                    if index >= len(node.args):
                        continue
                    # Unwrap tr()/trf() when passed as an argument to Qt methods.
                    arg_node = node.args[index]
                    if (
                        isinstance(arg_node, ast.Call)
                        and isinstance(arg_node.func, ast.Name)
                        and arg_node.func.id in ("tr", "trf")
                    ):
                        continue
                    for literal in candidates(arg_node):
                        if re.search(r"[A-Za-z]", literal):
                            found[literal].add(
                                f"{path.relative_to(ROOT).as_posix()}:{node.lineno}"
                            )
    return found, all_literals


_FIELD_RE = re.compile(r"\{[^{}]*\}")


def placeholders(text: str) -> int:
    stripped = text.replace("{{", "\0").replace("}}", "\1")
    return len(_FIELD_RE.findall(stripped))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="store_true",
        help="report findings without a failing exit status",
    )
    args = parser.parse_args()
    data = json.loads(CATALOG.read_text(encoding="utf-8-sig"))
    found, literals = extract()
    missing = sorted(
        key
        for key in found
        if key not in data or not isinstance(data[key], str) or not data[key]
    )
    dead = sorted(
        key
        for key in data
        if key not in literals
        and not any(
            key in literal or literal in key
            for literal in literals
            if len(literal) >= 3
        )
    )
    mismatch = sorted(
        key
        for key, value in data.items()
        if isinstance(value, str) and placeholders(key) != placeholders(value)
    )
    print(f"Missing ({len(missing)}):")
    for key in missing:
        print(f"  {key!r}  [{', '.join(sorted(found[key]))}]")
    print(f"Dead candidates ({len(dead)}; dynamic usage requires review):")
    for key in dead:
        print(f"  {key!r}")
    print(f"Placeholder mismatches ({len(mismatch)}):")
    for key in mismatch:
        print(f"  {key!r} -> {data[key]!r}")
    return 0 if args.report or not (missing or mismatch) else 1


if __name__ == "__main__":
    raise SystemExit(main())
