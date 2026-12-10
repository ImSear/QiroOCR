"""Merge consecutive, nearly identical subtitle lines in memory.

Port of ``clean_srt_file`` from the previous app, with two differences: it operates on
in-memory objects instead of re-reading the written .srt, and the hardcoded 0.80 threshold
is now configurable (``global.merge_similarity``).

videocr only groups frames separated by less than 0.09 s; OCR for the same line can
flicker (a different character on a stray frame) and split a single on-screen subtitle
into multiple events.
"""
from __future__ import annotations

from difflib import SequenceMatcher

from qiroocr.extraction.t2s_table import T2S
from qiroocr.models import ExtractedSub


STAGE_MIN_S = 0.4          # a subtitle stage lasting at least this long counts as its own line

_FOLD = {ord(a): b for a, b in zip(T2S[0::2], T2S[1::2])}


def fold(text: str) -> str:
    """Simplified form of each character, used only to COMPARE readings (never displayed).

    OCR reads the same line in traditional script on some frames and simplified script
    on others (沒完沒了 / 没完没了, 凈 / 净, 蕭 / 萧). To ``SequenceMatcher`` they looked
    like different texts (0.5 over 4 characters), splitting single phrases into fragments
    and breaking stage transitions because of script flicker.
    """
    return (text or "").translate(_FOLD)


def normalize_script(text: str, mode: str = "none") -> str:
    """Optionally normalize script (e.g., Traditional -> Simplified)."""
    if mode == "simplified":
        return fold(text)
    return text


def stage_frames_for(fps: float | None) -> int:
    """Frames each stage must last to count as its own line (more than 0.4 s)."""
    return max(6, round(STAGE_MIN_S * (fps or 25.0)) + 1)


def is_stage_text(a: str, b: str) -> bool:
    """Return whether one text is the other with added/removed text (not just punctuation).

    For example, "我" vs "我不知道". In long lines a one-letter difference is usually OCR
    noise rather than a new stage.
    """
    core = lambda t: fold("".join(c for c in t if c.isalnum()))
    a, b = core(a), core(b)
    if not a or not b or a == b or not (a in b or b in a):
        return False
    return abs(len(a) - len(b)) >= 2 or min(len(a), len(b)) <= 3


def _boxes_x_span(boxes) -> tuple[float, float] | None:
    """Return horizontal ``(min_x, max_x)`` span across polygon boxes, if available."""
    xs: list[float] = []
    for box in boxes or ():
        if not isinstance(box, (list, tuple)):
            continue
        for pt in box:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                xs.append(float(pt[0]))
    if len(xs) < 2:
        return None
    return min(xs), max(xs)


def is_layout_recentered_jump(a_text: str, a_boxes, b_text: str, b_boxes) -> bool:
    """Return whether a shorter substring is independently centered rather than edge-anchored.

    Distinguishes two centered dialogue cues (e.g., ``元`` -> ``元始天尊``) from a
    fade-in prefix anchored near one edge of the final text bounding box.
    """
    core = lambda t: fold("".join(c for c in (t or "") if c.isalnum()))
    ca, cb = core(a_text), core(b_text)
    if not ca or not cb or ca == cb:
        return False
    span_a = _boxes_x_span(a_boxes)
    span_b = _boxes_x_span(b_boxes)
    if span_a is None or span_b is None:
        return False
    if len(ca) < len(cb):
        short_s, long_s = ca, cb
        x0_s, x1_s = span_a
        x0_l, x1_l = span_b
    else:
        short_s, long_s = cb, ca
        x0_s, x1_s = span_b
        x0_l, x1_l = span_a
    if short_s not in long_s:
        return False
    w_s = max(1.0, x1_s - x0_s)
    w_l = max(1.0, x1_l - x0_l)
    len_diff = len(long_s) - len(short_s)
    if len_diff <= 0:
        return False
    cx_s = 0.5 * (x0_s + x1_s)
    cx_l = 0.5 * (x0_l + x1_l)
    char_w = w_l / float(max(1, len(long_s)))
    if len_diff == 1:
        if len(short_s) < 2:
            return False
        if not (x0_l < x0_s - 0.12 * char_w and x1_l > x1_s + 0.12 * char_w):
            return False
    elif w_l < w_s * 1.45:
        return False

    pos = long_s.find(short_s)
    expected_cx = x0_l + w_l * ((pos + 0.5 * len(short_s)) / float(len(long_s)))
    dw = max(1.0, w_l - w_s)
    return abs(cx_s - cx_l) <= 0.25 * dw and abs(cx_s - expected_cx) >= 0.35 * dw


def is_stage_pair(a: ExtractedSub, b: ExtractedSub, min_frames: int) -> bool:
    """Two consecutive lines that are different stages of one subtitle: both last >= 0.4 s.

    They are seen separately (the text grows or shrinks mid-sentence), so they must not
    be merged: merging loses one stage and stretches the other over both.
    """
    return (a.frame_end - a.frame_start + 1 >= min_frames and b.frame_end - b.frame_start + 1 >= min_frames
            and is_stage_text(a.text, b.text))


def merge_similar(subs: list[ExtractedSub], threshold: float = 0.80, max_gap_frames: int = 2,
                  stage_frames: int | None = None) -> list[ExtractedSub]:
    """Merge consecutive subtitles whose text similarity exceeds ``threshold`` (0..1)."""
    if not subs:
        return []
    stage_frames = stage_frames or stage_frames_for(25.0)

    ordered = sorted(subs, key=lambda s: s.frame_start)
    merged: list[ExtractedSub] = []
    current = ordered[0]

    for nxt in ordered[1:]:
        a = fold(current.text.replace(" ", ""))
        b = fold(nxt.text.replace(" ", ""))
        empty_before = int(nxt.validation.get("gap_before_empty_frames", 0) or 0)
        cur_dur = current.frame_end - current.frame_start + 1
        nxt_dur = nxt.frame_end - nxt.frame_start + 1
        fade_tail = min(cur_dur, nxt_dur) <= 2 and max(cur_dur, nxt_dur) >= 6 and min(current.confidence, nxt.confidence) < 0.92
        gap_ok = nxt.frame_start - current.frame_end <= (max(max_gap_frames, 3) if fade_tail else max_gap_frames)
        recentered = (
            cur_dur >= 3
            and nxt_dur >= 3
            and is_layout_recentered_jump(current.text, current.boxes, nxt.text, nxt.boxes)
        )
        sustained_stage_add = (
            cur_dur >= stage_frames
            and nxt_dur >= stage_frames
            and a != b
            and (a in b or b in a)
            and min(current.confidence, nxt.confidence) >= 0.94
        )
        candidate = (a and b and nxt.zone_id == current.zone_id and not current.edited and not nxt.edited
                     and gap_ok
                     and current.event_kind == nxt.event_kind
                     and current.event_kind != "sign"
                     and not (empty_before >= 2 and cur_dur >= 3 and nxt_dur >= 3)
                     and not recentered
                     and not sustained_stage_add)
        similar = (candidate and SequenceMatcher(None, a, b).ratio() > threshold
                   and not is_stage_pair(current, nxt, stage_frames))
        # Handle a single changed character in a short line below the similarity threshold.
        variant = (candidate and not similar
                   and _one_char_variant(a, b, current.confidence, nxt.confidence))
        if similar or variant:
            if not current.original: current.original = current.snapshot()
            current.validation.setdefault("merge_members", []).append(nxt.to_dict())
            current.candidates.extend(c for c in nxt.candidates if c not in current.candidates)
            current.frame_end = max(current.frame_end, nxt.frame_end)
            script_only = a == b and current.text.replace(" ", "") != nxt.text.replace(" ", "")
            if variant or script_only:
                # Two readings of equal length (or differing only in traditional/simplified
                # script): prefer the higher OCR confidence reading.
                better = nxt.confidence > current.confidence
            else:
                better = _prefer(nxt.text, current.text)
            if better:
                # Keep the chosen reading AND its provenance so a later Lens retry
                # re-reads the exact frame that produced this text.
                current.text = nxt.text
                current.paddle_text = nxt.paddle_text
                current.best_frame = nxt.best_frame
                current.boxes = nxt.boxes
                current.confidence = nxt.confidence
            else:
                current.confidence = max(current.confidence, nxt.confidence)
        else:
            merged.append(current)
            current = nxt

    merged.append(current)
    return merged


ONE_CHAR_MAX_CONF = 0.95   # above this limit, treat different readings as distinct lines
ONE_CHAR_MIN_LEN = 3       # in 1-2 chars, one change can genuinely be another line


def _one_char_variant(a: str, b: str, conf_a: float, conf_b: float) -> bool:
    """Return whether two readings may be the same line with one character changed.

    Occurs with a traditional/simplified variant (``没``/``沒``, ``呐``/``吶``) or visually
    similar character (``自``/``白``): OCR reads one variant in some frames and another in
    the next, and ``SequenceMatcher`` yields 0.67-0.75 on 3-4 character lines (below 0.80),
    splitting the subtitle into two consecutive events. Merge only if both readings have
    the same length, differ by one character, and at least one is uncertain: two distinct
    adjacent lines usually read with high confidence on both.
    """
    if len(a) != len(b) or len(a) < ONE_CHAR_MIN_LEN or a == b:
        return False
    if sum(x != y for x, y in zip(a, b)) != 1:
        return False
    return min(conf_a, conf_b) < ONE_CHAR_MAX_CONF


def _prefer(candidate: str, current: str) -> bool:
    """Return whether the new text is a better reading than the current one.

    Same criterion as the previous app: prefer readings with spaces (OCR sometimes drops
    them), otherwise prefer the longer reading (usually means no characters were dropped).
    """
    if " " in candidate and " " not in current:
        return True
    if " " in current and " " not in candidate:
        return False
    return len(candidate) > len(current)
