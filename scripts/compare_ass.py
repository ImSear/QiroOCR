"""Compare ASS dialogues. Timestamps are expressed in frames (30 fps by default)."""
import argparse
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

EXACT_DROP_PP = 0.1
CER_INCREASE_PP = 0.05
MIN_OVERLAP = 0.5


def read_ass(path, excluded=("names",)):
    events, fields, active = [], None, False
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("["):
            active = line.lower() == "[events]"
        elif active and line.lower().startswith("format:"):
            fields = [v.strip().lower() for v in line.split(":", 1)[1].split(",")]
        elif active and line.lower().startswith("dialogue:"):
            if not fields or fields[-1] != "text":
                raise ValueError("ASS format missing Text as last field")
            values = line.split(":", 1)[1].split(",", len(fields) - 1)
            if len(values) != len(fields):
                raise ValueError("Incomplete Dialogue event")
            row = dict(zip(fields, (v.strip() for v in values)))
            if row.get("style", "").casefold() in excluded:
                continue
            def seconds(value):
                h, m, s = value.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            text = re.sub(r"\{[^}]*\}", "", row["text"])
            text = text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
            events.append((seconds(row["start"]), seconds(row["end"]), text))
    return sorted(events)


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def compare(candidates, references, fps=30):
    options = []
    for i, candidate in enumerate(candidates):
        for j, reference in enumerate(references):
            overlap = max(0, min(candidate[1], reference[1]) - max(candidate[0], reference[0]))
            duration = max(candidate[1] - candidate[0], reference[1] - reference[0])
            ratio = overlap / duration if duration > 0 else 0
            if ratio >= MIN_OVERLAP:
                similarity = SequenceMatcher(None, candidate[2], reference[2], autojunk=False).ratio()
                options.append((similarity, ratio, -abs(candidate[0] - reference[0]), i, j))
    used_c, used_r, pairs = set(), set(), []
    for _, _, _, i, j in sorted(options, reverse=True):
        if i not in used_c and j not in used_r:
            used_c.add(i); used_r.add(j); pairs.append((i, j))
    omitted = [j for j in range(len(references)) if j not in used_r]
    extra = [i for i in range(len(candidates)) if i not in used_c]
    edits = sum(distance(candidates[i][2], references[j][2]) for i, j in pairs)
    edits += sum(len(references[j][2]) for j in omitted) + sum(len(candidates[i][2]) for i in extra)
    chars = sum(len(r[2]) for r in references)
    def timing(k):
        # Round the difference rather than each timestamp: ASS quantizes to centiseconds and
        # Aegisub places timestamps half a frame before the frame boundary.
        errors = sorted(round(abs(candidates[i][k] - references[j][k]) * fps) for i, j in pairs)
        return {"media_abs_frames": sum(errors) / len(errors) if errors else 0,
                "p95_abs_frames": errors[math.ceil(.95 * len(errors)) - 1] if errors else 0,
                "max_abs_frames": max(errors, default=0), "lineas_ge_1_frame": sum(x >= 1 for x in errors)}
    exact = sum(candidates[i][2] == references[j][2] for i, j in pairs)
    exact_pct = 100 * exact / len(references) if references else (100 if not candidates else 0)
    cer = 100 * edits / chars if chars else (0 if edits == 0 else 100 * edits)
    start, end = timing(0), timing(1)
    verdict = exact_pct >= 100 - EXACT_DROP_PP and cer <= CER_INCREASE_PP and not omitted and not start["lineas_ge_1_frame"] and not end["lineas_ge_1_frame"]
    return {"candidato_lineas": len(candidates), "referencia_lineas": len(references), "emparejadas": len(pairs),
            "exactas": exact, "exactas_pct": exact_pct, "cer_pct": cer, "ediciones": edits,
            "omitidas": len(omitted), "de_mas": len(extra), "inicio": start, "fin": end,
            "veredicto": "OK" if verdict else "NO"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidato"); parser.add_argument("referencia")
    parser.add_argument("--style-exclude", action="append")
    parser.add_argument("--json"); parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    excluded = {x.casefold() for x in (args.style_exclude or ["Names"])}
    result = compare(read_ass(args.candidato, excluded), read_ass(args.referencia, excluded), args.fps)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    print(report)
    if args.json:
        Path(args.json).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
