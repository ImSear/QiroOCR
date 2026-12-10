"""Typical episode-ending clutter that OCR reads as dialogue.

* Scrolling credits (~200 "lines" of ~0.2 s with 2-3 lines of roles and names):
  real dialogue lasts 1-5 s and rarely shows many consecutive multi-line frames, so a
  long run of short multi-line or credit-keyword lines is the end credits roll.
* Fade remnants (karaoke lines fading letter by letter, e.g., "光照亮" then "照"):
  a short line adjacent to a neighboring line whose characters all appear inside it.

Nothing is permanently deleted: lines are marked ``deleted`` with a reason and can be
restored from the table.
"""
from __future__ import annotations

import re

from qiroocr.extraction.postprocess import is_stage_pair, stage_frames_for
from qiroocr.models import ExtractedSub

CREDIT_WORDS = re.compile(
    r"导演|监制|编剧|制片|出品|策划|总监|原画|配音|声优|作曲|作词|编曲|演唱|剪辑|动画|后期|特效|美术|"
    r"分镜|统筹|支持|顾问|版权|鸣谢|合作|发行|制作|宣发|运营|摄影|灯光|渲染|建模|绑定|合成|录音|混音|"
    r"有限公司|工作室|STAFF|Staff")


def _norm(text: str) -> str:
    return "".join(str(text or "").split())


def _rows(by_zone: dict, sign_zone: str) -> list[list[ExtractedSub]]:
    return [sorted((s for s in subs if not s.deleted and _norm(s.text)), key=lambda s: s.frame_start)
            for zid, subs in by_zone.items() if zid != sign_zone]


def drop_credits(by_zone: dict, fps: float, cfg: dict | None = None, sign_zone: str = "__automatic_signs__") -> int:
    """Mark credit runs and return the number of lines removed."""
    cfg = cfg or {}
    short_s = float(cfg.get("credits_line_s", 1.5))
    gap_s = float(cfg.get("credits_gap_s", 5.0))
    min_lines = int(cfg.get("credits_min_lines", 10))
    min_span_s = float(cfg.get("credits_min_span_s", 15.0))
    removed = 0
    for rows in _rows(by_zone, sign_zone):
        run: list[ExtractedSub] = []

        def close():
            nonlocal removed
            if not run:
                return
            strong = sum(1 for s in run if "\n" in s.text.strip() or CREDIT_WORDS.search(s.text))
            span = (run[-1].frame_end + 1 - run[0].frame_start) / fps
            kw_hits = sum(1 for s in run if CREDIT_WORDS.search(s.text))
            fast_frac = sum(1 for s in run if (s.frame_end + 1 - s.frame_start) / fps <= 0.40) * 10 >= len(run) * 6
            is_credits = strong >= min_lines and strong * 2 >= len(run) and span >= min_span_s
            is_fast_fragmented = len(run) >= 25 and span >= 20.0 and kw_hits >= 2 and fast_frac
            if is_credits or is_fast_fragmented:
                for s in run:
                    s.discard("credits")
                    s.flagged = "End credits (run of short lines with roles and names)"
                removed += len(run)
            run.clear()

        for sub in rows:
            duration = (sub.frame_end + 1 - sub.frame_start) / fps
            if duration > short_s:
                close()
                continue
            if run and (sub.frame_start - run[-1].frame_end - 1) / fps > gap_s:
                close()
            run.append(sub)
        close()
    return removed


def _extent(boxes) -> tuple[float, float, float, float] | None:
    pts = [p for box in boxes or [] for p in box]
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _moved_from_neighbour(sub: ExtractedSub, other: ExtractedSub) -> bool:
    """Return whether the short text is displaced from its position in the neighboring line.

    Fade remnants (karaoke) stay in the exact position their characters occupied. A short
    reply that repeats part of the previous line ("元始哥哥你没事吧" -> "没事") appears
    re-centered far from where that word was. This check applies only when the neighbor is
    a single line and both bounding boxes exist; otherwise keep the existing deletion rule.
    """
    full, chars = _norm(other.text), _norm(sub.text)
    if "\n" in other.text.strip() or "\n" in sub.text.strip():
        return False
    idx = full.find(chars)
    a, b = _extent(sub.boxes), _extent(other.boxes)
    if idx < 0 or not chars or a is None or b is None:
        return False
    vertical = (b[3] - b[1]) > (b[2] - b[0])
    lo, hi = (1, 3) if vertical else (0, 2)
    start, length = b[lo], b[hi] - b[lo]
    if length <= 0:
        return False
    expected = start + (idx + len(chars) / 2) / len(full) * length
    actual = (a[lo] + a[hi]) / 2
    # Real fade fragments stay within 0.4 characters of their position (measured on 6 episodes).
    # A newly re-centered line that is a prefix/suffix of its neighbor shifts by (n - k) / 2
    # characters: with the old tolerance (1.25 characters + 10 px), "陈明" after "陈明哥哥"
    # (1 character shift) was wrongly deleted.
    tolerance = 0.7 * length / len(full)
    return abs(actual - expected) > tolerance


def drop_fade_residue(by_zone: dict, fps: float, cfg: dict | None = None, sign_zone: str = "__automatic_signs__") -> int:
    """Mark remnants of a line appearing or fading letter by letter."""
    cfg = cfg or {}
    max_s = float(cfg.get("residue_max_s", 0.7))
    touch = max(1, round(float(cfg.get("residue_gap_s", 0.12)) * fps))
    stage_frames = stage_frames_for(fps)
    removed = 0
    for rows in _rows(by_zone, sign_zone):
        for i, sub in enumerate(rows):
            if (sub.frame_end + 1 - sub.frame_start) / fps > max_s or sub.edited:
                continue
            chars = _norm(sub.text)
            for other, gap in ((rows[i - 1] if i else None, lambda o: sub.frame_start - o.frame_end - 1),
                               (rows[i + 1] if i + 1 < len(rows) else None, lambda o: o.frame_start - sub.frame_end - 1)):
                if other is None or other.deleted or gap(other) > touch:
                    continue
                full = _norm(other.text)
                if len(full) > len(chars) and (other.frame_end - other.frame_start) > (sub.frame_end - sub.frame_start) \
                        and all(full.count(c) >= chars.count(c) for c in set(chars)) \
                        and not _moved_from_neighbour(sub, other) \
                        and not is_stage_pair(sub, other, stage_frames):
                    # A stage lasting >= 0.4 s ("快" then "快开门") is seen as its own line,
                    # not as the remnant of a line appearing letter by letter.
                    sub.discard("fade_residue")
                    sub.flagged = f'Remnant of "{other.text.strip()}" as it appears or fades'
                    removed += 1
                    break
    return removed


def clean_ending(by_zone: dict, fps: float, cfg: dict | None = None) -> str:
    """Run all three cleanup passes and return a UI notice (or "")."""
    from qiroocr.extraction.zone_filter import analyze_zone_style
    cfg = cfg or {}
    credits = drop_credits(by_zone, fps, cfg) if cfg.get("drop_credits", True) else 0
    residue = drop_fade_residue(by_zone, fps, cfg) if cfg.get("drop_residue", True) else 0
    outliers = analyze_zone_style(by_zone, fps, cfg) if cfg.get("zone_style_filter", True) else 0
    parts = []
    if credits:
        parts.append(f"{credits} end-credit lines")
    if residue:
        parts.append(f"{residue} remnants of fading lines")
    if outliers:
        parts.append(f"{outliers} out-of-baseline flashes")
    if not parts:
        return ""
    summary = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]}"
    return f"Removed {summary} (can be restored from the table)."
