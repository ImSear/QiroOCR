"""Evaluate ASS/SRT OCR subtitles using only the Python standard library."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import statistics


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    text: str
    style: str = ""


def timestamp(value):
    parts = value.strip().replace(",", ".").split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid timestamp: {value!r}")
    hours, minutes, seconds = map(float, parts)
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"Invalid timestamp: {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def clean_ass(text):
    return re.sub(r"\{[^}]*\}", "", text).replace(r"\N", "\n").replace(r"\n", "\n")


def parse_ass(contents):
    fields = "Layer Start End Style Name MarginL MarginR MarginV Effect Text".lower().split()
    events = []
    in_events = False
    for line_number, line in enumerate(contents.splitlines(), 1):
        line = line.strip()
        if line.startswith("["):
            in_events = line.lower() == "[events]"
            continue
        if not in_events or ":" not in line:
            continue
        kind, payload = line.split(":", 1)
        if kind.lower() == "format":
            fields = [field.strip().lower() for field in payload.split(",")]
        elif kind.lower() == "dialogue":
            try:
                # Split around Text from both ends, even when Text is not last.
                text_index = fields.index("text")
                left = payload.lstrip().split(",", text_index)
                tail = left.pop()
                right_count = len(fields) - text_index - 1
                values = left + (tail.rsplit(",", right_count) if right_count else [tail])
                if len(values) != len(fields):
                    raise ValueError("Incorrect field count")
                row = dict(zip(fields, values))
                event = Event(timestamp(row["start"]), timestamp(row["end"]),
                              clean_ass(row["text"]), row.get("style", "").strip())
                if event.end < event.start:
                    raise ValueError("End time precedes start time")
                events.append(event)
            except (ValueError, KeyError) as exc:
                raise ValueError(f"ASS line {line_number}: {exc}") from exc
    return events


def parse_srt(contents):
    events = []
    pattern = re.compile(r"^\s*(\d+:\d{2}:\d{2}[,.]\d+)\s*-->\s*"
                         r"(\d+:\d{2}:\d{2}[,.]\d+)(?:\s+.*)?$")
    for block in re.split(r"\n\s*\n", contents.replace("\r\n", "\n").strip()):
        lines = block.splitlines()
        for index, line in enumerate(lines[:2]):
            match = pattern.match(line)
            if match:
                start, end = map(timestamp, match.groups())
                if end < start:
                    raise ValueError("SRT: end time precedes start time")
                events.append(Event(start, end, "\n".join(lines[index + 1:])))
                break
        else:
            if block.strip():
                raise ValueError(f"Invalid SRT block: {block[:80]!r}")
    return events


def read_events(path):
    path = Path(path)
    contents = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".ass":
        return parse_ass(contents)
    if path.suffix.lower() == ".srt":
        return parse_srt(contents)
    raise ValueError("Expected an .ass or .srt file")


PUNCTUATION = set("，。！？、；：“”‘’（）《》…—·,.!?;:'\"()-~")


def normalize(text):
    text = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c
                   for c in text)
    return "".join(c for c in text if not c.isspace() and c not in PUNCTUATION)


def levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def nearby(a, b):
    return max(a.start, b.start) - min(a.end, b.end) <= 0.3 + 1e-9


def iou(a, b):
    intersection = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return intersection / union if union else float(a.start == b.start)


def group_count(single, multiple):
    """Count exact normalized concatenations of >=2 consecutive nearby events.

    Diagnostic only: these groups do not change the one-to-one metrics.
    """
    ordered = sorted(multiple, key=lambda e: (e.start, e.end))
    count = 0
    for target in single:
        wanted = normalize(target.text)
        if not wanted:
            continue
        found = False
        for first, event in enumerate(ordered):
            if not nearby(target, event):
                continue
            combined = ""
            for last in range(first, len(ordered)):
                part = ordered[last]
                if not nearby(target, part):
                    break
                if last > first and part.start - ordered[last - 1].end > 0.3 + 1e-9:
                    break
                combined += normalize(part.text)
                if not wanted.startswith(combined):
                    break
                if last > first and combined == wanted:
                    found = True
                    break
            if found:
                break
        count += found
    return count


def evaluate(refs, preds):
    rt, pt = [normalize(e.text) for e in refs], [normalize(e.text) for e in preds]
    candidates = []
    for r, ref in enumerate(refs):
        for p, pred in enumerate(preds):
            if nearby(ref, pred):
                distance = levenshtein(rt[r], pt[p])
                similarity = 1 - distance / max(len(rt[r]), len(pt[p]), 1)
                candidates.append((0.5 * iou(ref, pred) + 0.5 * similarity, r, p, distance))
    matches, used = {}, set()
    for _, r, p, distance in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        if r not in matches and p not in used:
            matches[r] = (p, distance)
            used.add(p)
    n = len(matches)
    recall = n / len(refs) if refs else 0.0
    precision = n / len(preds) if preds else 0.0
    start_errors, end_errors, overlaps = [], [], []
    rows = []
    exact = edits = matched_chars = 0
    within = {100: 0, 250: 0, 500: 0}
    for r, ref in enumerate(refs):
        row = dict(ref_start=ref.start, ref_end=ref.end, ref_text=ref.text,
                   pred_start="", pred_end="", pred_text="", start_err_ms="",
                   end_err_ms="", edit_distance=len(rt[r]), status="missing")
        if r in matches:
            p, distance = matches[r]
            pred = preds[p]
            se, ee = (pred.start - ref.start) * 1000, (pred.end - ref.end) * 1000
            start_errors.append(abs(se))
            end_errors.append(abs(ee))
            overlaps.append(iou(ref, pred))
            for limit in within:
                within[limit] += max(abs(se), abs(ee)) <= limit + 1e-7
            exact += rt[r] == pt[p]
            edits += distance
            matched_chars += len(rt[r])
            status = "text_diff" if rt[r] != pt[p] else ("timing" if max(abs(se), abs(ee)) > 250 + 1e-7 else "ok")
            row.update(pred_start=pred.start, pred_end=pred.end, pred_text=pred.text,
                       start_err_ms=se, end_err_ms=ee, edit_distance=distance, status=status)
        rows.append(row)
    global_edits = edits + sum(len(rt[r]) for r in range(len(refs)) if r not in matches)
    for p, pred in enumerate(preds):
        if p not in used:
            global_edits += len(pt[p])
            rows.append(dict(ref_start="", ref_end="", ref_text="", pred_start=pred.start,
                             pred_end=pred.end, pred_text=pred.text, start_err_ms="",
                             end_err_ms="", edit_distance=len(pt[p]), status="extra"))
    ref_chars = sum(map(len, rt))
    # A zero-character reference has CER 0 only when there are no edits.
    cer_global = global_edits / max(ref_chars, 1)
    accuracy = max(0.0, 1 - cer_global)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    timing = dict(mean_abs_start_error_ms=statistics.mean(start_errors) if n else None,
                  median_abs_start_error_ms=statistics.median(start_errors) if n else None,
                  mean_abs_end_error_ms=statistics.mean(end_errors) if n else None,
                  median_abs_end_error_ms=statistics.median(end_errors) if n else None)
    timing.update({f"both_within_{limit}ms_pct": 100 * number / n if n else 0.0
                   for limit, number in within.items()})
    report = dict(ref_events=len(refs), pred_events=len(preds), matched=n,
                  recall=recall, precision=precision,
                  exact_text_rate=exact / len(refs) if refs else 0.0,
                  cer_matched=edits / max(matched_chars, 1), cer_global=cer_global,
                  char_accuracy=accuracy, timing=timing,
                  mean_temporal_iou=statistics.mean(overlaps) if n else 0.0,
                  splits=group_count(refs, preds), merges=group_count(preds, refs),
                  overall_score_pct=100 * (0.5 * accuracy + 0.3 * f1 +
                      0.2 * (within[250] / len(refs) if refs else 0.0)))
    return report, rows


def selftest():
    parsed = parse_ass("[Events]\nFormat: Style, End, Text, Start\n"
                       r"Dialogue: Dialogues,0:00:02.00,{\i1}你,好\N世界,0:00:01.00")
    assert parsed == [Event(1, 2, "你,好\n世界", "Dialogues")]
    assert normalize(" ＡＢＣ！你，好。\n（世界） ") == "ABC你好世界"
    assert parse_srt("1\n00:00:01,000 --> 00:00:02,000\n你好\n世界\n") == [Event(1, 2, "你好\n世界")]
    refs = [Event(1, 2, "你好"), Event(5, 6, "世界")]
    preds = [Event(1, 2, "你好！"), Event(9, 10, "额外")]
    report, rows = evaluate(refs, preds)
    assert report["matched"] == 1 and report["recall"] == report["precision"] == 0.5
    assert report["cer_matched"] == 0 and report["cer_global"] == 1
    assert [row["status"] for row in rows] == ["ok", "missing", "extra"]
    report, _ = evaluate(refs, refs)
    assert report["recall"] == 1 and report["overall_score_pct"] == 100
    assert group_count([Event(1, 3, "你好世界")], [Event(1, 2, "你好"), Event(2, 3, "世界")]) == 1
    print("Selftest: all checks passed.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCR ASS/SRT subtitles.")
    parser.add_argument("--pred")
    parser.add_argument("--ref")
    parser.add_argument("--styles", default="Dialogues")
    parser.add_argument("--start", type=timestamp)
    parser.add_argument("--end", type=timestamp)
    parser.add_argument("--out")
    parser.add_argument("--details")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.pred or not args.ref:
        parser.error("--pred and --ref are required")
    if Path(args.ref).suffix.lower() != ".ass":
        parser.error("--ref must be an .ass file")
    if args.start is not None and args.end is not None and args.end <= args.start:
        parser.error("--end must be greater than --start")
    styles = {s.strip() for s in args.styles.split(",") if s.strip()}
    def in_window(event):
        return ((args.start is None or event.end > args.start) and
                (args.end is None or event.start < args.end))
    try:
        refs = [e for e in read_events(args.ref) if e.style in styles and in_window(e)]
        preds = [e for e in read_events(args.pred) if in_window(e)]
        report, rows = evaluate(refs, preds)
        if args.out:
            Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.details:
            columns = "ref_start ref_end ref_text pred_start pred_end pred_text start_err_ms end_err_ms edit_distance status".split()
            with open(args.details, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Events: ref={report['ref_events']}, pred={report['pred_events']}, matched={report['matched']}")
    print(f"Recall: {report['recall']:.6f} | Precision: {report['precision']:.6f} | Exact text: {report['exact_text_rate']:.2%}")
    print(f"Matched CER: {report['cer_matched']:.6f} | Global CER: {report['cer_global']:.6f} | Char accuracy: {report['char_accuracy']:.2%}")
    print("Absolute timing errors (ms): " + ", ".join(
        f"{label}={report['timing'][key]:.2f}" if report['timing'][key] is not None else f"{label}=no pairs"
        for label, key in [("start mean", "mean_abs_start_error_ms"), ("start median", "median_abs_start_error_ms"),
                           ("end mean", "mean_abs_end_error_ms"), ("end median", "median_abs_end_error_ms")]))
    print("Both errors within threshold: " + ", ".join(
        f"{limit} ms={report['timing'][f'both_within_{limit}ms_pct']:.2f}%" for limit in (100, 250, 500)))
    print(f"Mean temporal IoU: {report['mean_temporal_iou']:.6f} | Splits: {report['splits']} | Merges: {report['merges']}")
    print(f"Overall score: {report['overall_score_pct']:.2f}%")
    if not args.out:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
