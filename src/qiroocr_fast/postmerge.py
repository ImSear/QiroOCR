"""Merge short fragments produced by fades or background noise.

Partial readings are nearly substrings of their neighbors. Merge them into one
event spanning their combined times and retaining the longest text.
"""
from __future__ import annotations

import re

_PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》…—·,.!?;:'\"()\-~]")


def _n(t: str) -> str:
    return _PUNCT.sub("", t)


def approx_in(short: str, long: str, tol: float) -> bool:
    """Check whether ``short`` appears in ``long`` as a substring within tol*len(short) edits (Sellers)."""
    if not short:
        return True
    if short in long:
        return True
    k = int(tol * len(short)) if len(short) >= 4 else 0
    if k == 0:
        return False
    prev = [0] * (len(long) + 1)
    for i, x in enumerate(short, 1):
        cur = [i]
        for j, y in enumerate(long, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev) <= k


def absorb_fragments(rows: list[dict], gap: float = 0.5, tol: float = 0.25, max_frag: float = 0.45) -> list[dict]:
    """Return new rows from time-sorted dicts with start, end, and text.

    Only absorb short fragments (``max_frag``) or brief wipe-ins: fades produce brief
    partial readings, while longer staged text (e.g. 好 → 好哇) can be a separate
    reference event."""
    out: list[dict] = []
    for r in sorted(rows, key=lambda r: (r["start"], r["end"])):
        if out:
            p = out[-1]
            a, b = _n(p["text"]), _n(r["text"])
            if r["start"] - p["end"] <= gap and a and b:
                long_, short_ = (p, r) if len(a) >= len(b) else (r, p)
                la, sb = _n(long_["text"]), _n(short_["text"])
                short_dur = float(short_["end"] - short_["start"])
                wipe_in = (
                    (r["start"] - p["end"] <= 0.16)
                    and short_dur <= 0.36
                    and len(sb) >= 2
                    and (la.startswith(sb) or la.endswith(sb))
                )
                if (short_dur <= max_frag or wipe_in) and approx_in(sb, la, tol):
                    keep = long_
                    if len(la) == len(sb) and (short_["end"] - short_["start"]) > (long_["end"] - long_["start"]):
                        keep = short_
                    merged = dict(keep)
                    merged["start"], merged["end"] = min(p["start"], r["start"]), max(p["end"], r["end"])
                    if "t_start" in p and "t_start" in r:
                        merged["t_start"], merged["t_end"] = min(p["t_start"], r["t_start"]), max(p["t_end"], r["t_end"])
                    merged.setdefault("notes", [])
                    merged["notes"] = list(merged["notes"]) + [f"absorbed({_n(short_['text'])})"]
                    out[-1] = merged
                    continue
        out.append(dict(r))
    return out
