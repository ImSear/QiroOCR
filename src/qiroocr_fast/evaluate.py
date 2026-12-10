"""Bridge to the evaluator in scripts/eval_onejev_lens.py."""
from __future__ import annotations

import importlib.util

from .engines import ROOT


def _module():
    spec = importlib.util.spec_from_file_location("eval_onejev_lens", ROOT / "scripts/eval_onejev_lens.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def skip_intervals(ref, min_gap=45.0, non_cjk=False):
    """Return long gaps between reference dialogue events for exclusion (ending, insert songs).

    With ``non_cjk``, also exclude reference events without any Chinese characters
    (e.g., English lines or non-Chinese OCR targets).
    """
    import re
    m = _module()
    ev = sorted((e for e in m.read_events(ref) if e.style == "Dialogues"), key=lambda e: e.start)
    out = [(a.end + 0.5, b.start - 0.5) for a, b in zip(ev, ev[1:]) if b.start - a.end >= min_gap]
    if non_cjk:
        out += [(e.start, e.end) for e in ev if not re.search(r"[㐀-鿿]", e.text)]
    return out


def evaluate(pred, ref, start=None, end=None, styles=("Dialogues",), exclude=(), fold_variants=False):
    """Compare predictions after optionally converting both sides to simplified Chinese.

    Reference files may contain scattered traditional variants that are not OCR errors.
    """
    m = _module()
    t0 = m.timestamp(start) if start else None
    t1 = m.timestamp(end) if end else None
    out_ex = lambda e: not any(e.start < b and e.end > a for a, b in exclude)
    inside = lambda e: (t0 is None or e.end > t0) and (t1 is None or e.start < t1) and out_ex(e)
    refs = [e for e in m.read_events(ref) if e.style in styles and inside(e)]
    preds = [e for e in m.read_events(pred) if inside(e)]
    if fold_variants:
        import dataclasses
        try:
            from opencc import OpenCC
            _t2s = OpenCC("t2s").convert
        except ImportError:
            from qiroocr.extraction.postprocess import fold as _t2s
        refs = [dataclasses.replace(e, text=_t2s(e.text)) for e in refs]
        preds = [dataclasses.replace(e, text=_t2s(e.text)) for e in preds]
    report, rows = m.evaluate(refs, preds)
    report["details"] = rows
    return report
