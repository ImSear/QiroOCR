"""Group bursts of partial OCR readings of the same subtitle.

Motivating example (measured on a real episode):

    0:05:55.52 -> 0:05:55.60  立      2 frames
    0:05:55.60 -> 0:05:55.80  位
    0:05:55.84 -> 0:05:55.96  二位    <- the correct reading
    0:05:56.08 -> 0:05:56.12  V       1 frame

All four are the same subtitle. ``merge_similar`` does not merge them because it compares
with ``SequenceMatcher > 0.80`` and on 1-2 character strings that metric collapses:
``位`` vs ``二位`` is 0.67 and ``立`` vs ``位`` is 0.

Here the criterion fits what actually happens much better:

* **temporal proximity** -- fragments are right next to each other (gaps of hundredths);
* **character containment** -- partial readings lie *inside* the full reading
  (``位`` ⊂ ``二位``), the signature of OCR catching the line piece by piece.

Only clear cases are grouped automatically. Ambiguous ones are offered as suggestions
for user confirmation, and any grouping can be undone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

from qiroocr.cleanup import language
from qiroocr.extraction.postprocess import (
    fold,
    is_layout_recentered_jump,
    is_stage_pair,
    stage_frames_for,
)
from qiroocr.models import ExtractedSub

# Burst states.
AUTO = "auto"           # clear: grouped without prompting
SUGGEST = "suggested"   # ambiguous: goes to suggestions dialog
LOOSE = "loose"         # not grouped


@dataclass
class Burst:
    """A group of consecutive lines in the same zone that may be a single line."""

    members: list[ExtractedSub] = field(default_factory=list)
    kind: str = LOOSE
    reason: str = ""

    @property
    def zone_name(self) -> str:
        return self.members[0].zone_name if self.members else ""

    @property
    def frame_start(self) -> int:
        return min(m.frame_start for m in self.members)

    @property
    def frame_end(self) -> int:
        return max(m.frame_end for m in self.members)

    def span_seconds(self, fps: float) -> float:
        return (self.frame_end - self.frame_start + 1) / fps if fps else 0.0

    def texts(self) -> list[str]:
        return [m.text for m in self.members]


def _is_distinct_repetition(a: ExtractedSub, b: ExtractedSub, fps: float, cfg_grouping: dict) -> bool:
    """Return whether these are two separate utterances of the same text (e.g., 'Dad' ... gap ... 'Dad')."""
    if not cfg_grouping.get("protect_repeated_dialogues", True):
        return False
    na = fold(_norm(a.text))
    nb = fold(_norm(b.text))
    if not na or na != nb:
        return False
    gap_frames = b.frame_start - a.frame_end - 1
    dur_a = a.frame_end - a.frame_start + 1
    dur_b = b.frame_end - b.frame_start + 1
    fps = fps or 25.0
    min_stable = int(cfg_grouping.get("repeat_min_stable_frames", max(4, round(0.16 * fps))))
    min_gap = int(cfg_grouping.get("repeat_min_gap_frames", max(2, round(0.08 * fps))))
    if b.validation.get("gap_verified_empty"):
        return True
    if gap_frames >= 1 and a.validation.get("temporal", {}).get("confirmed") and b.validation.get("temporal", {}).get("confirmed"):
        return True
    if int(b.validation.get("gap_before_empty_frames", 0) or 0) >= 2 and dur_a >= 3 and dur_b >= 3:
        return True
    if gap_frames >= min_gap and dur_a >= min_stable and dur_b >= min_stable:
        return True
    return False


def _is_distinct_dialogue_break(a: ExtractedSub, b: ExtractedSub, fps: float, cfg_grouping: dict) -> bool:
    """Return whether two consecutive subtitles represent distinct dialogue cues."""
    if _is_distinct_repetition(a, b, fps, cfg_grouping):
        return True
    if b.validation.get("gap_verified_empty"):
        return True
    dur_a = a.frame_end - a.frame_start + 1
    dur_b = b.frame_end - b.frame_start + 1
    empty_before = int(b.validation.get("gap_before_empty_frames", 0) or 0)
    if empty_before >= 2 and dur_a >= 3 and dur_b >= 3:
        return True
    if dur_a >= 3 and dur_b >= 3 and is_layout_recentered_jump(a.text, a.boxes, b.text, b.boxes):
        return True
    na = fold("".join(c for c in _norm(a.text) if c.isalnum()))
    nb = fold("".join(c for c in _norm(b.text) if c.isalnum()))
    if (
        na
        and nb
        and na != nb
        and 2 <= min(len(na), len(nb))
        and max(len(na), len(nb)) <= 3
        and not (na in nb or nb in na)
        and dur_a >= 4
        and dur_b >= 4
        and min(float(a.confidence or 0.0), float(b.confidence or 0.0)) >= 0.90
    ):
        return True
    return False


# ── Detection ────────────────────────────────────────────────────────────────
def find_bursts(subs: list[ExtractedSub], fps: float, cfg) -> list[Burst]:
    """Group nearby lines by zone and classify each burst."""
    g = cfg.grouping
    max_gap = float(g.get("max_gap_s", 0.30))
    max_span = float(g.get("max_burst_s", 1.50))
    short_len = int(g.get("short_len", 4))
    profile = language.profile_of(cfg)
    merge_threshold = float(cfg.globals.get("merge_similarity", 0.80))
    fps = fps or 25.0
    stage_frames = stage_frames_for(fps)

    bursts: list[Burst] = []
    by_zone: dict[str, list[ExtractedSub]] = {}
    for sub in subs:
        if not sub.deleted:
            by_zone.setdefault(sub.zone_id, []).append(sub)

    for zone_subs in by_zone.values():
        ordered = sorted(zone_subs, key=lambda s: (s.frame_start, s.frame_end))
        current: list[ExtractedSub] = []
        for sub in ordered:
            if not current:
                current = [sub]
                continue
            gap = (sub.frame_start - max(m.frame_end for m in current)) / fps
            span = (sub.frame_end - current[0].frame_start + 1) / fps
            same = all(fold(_norm(m.text)) == fold(_norm(sub.text)) for m in current)
            repeat_break = _is_distinct_dialogue_break(current[-1], sub, fps, g)
            # Identical text split into pieces (e.g., "啊" 1.5 s + "啊" 1 frame): no duration limit,
            # unless a real visual pause was detected between two repeated utterances.
            if not repeat_break and gap <= max_gap and (span <= max_span or same):
                current.append(sub)
            else:
                if len(current) > 1:
                    bursts.append(_classify(current, profile, short_len, merge_threshold, stage_frames, fps, g))
                current = [sub]
        if len(current) > 1:
            bursts.append(_classify(current, profile, short_len, merge_threshold, stage_frames, fps, g))

    return [b for b in bursts if b.kind != LOOSE]


def _classify(members: list[ExtractedSub], profile, short_len: int,
              merge_threshold: float, stage_frames: int = 10,
              fps: float = 25.0, cfg_grouping: dict | None = None) -> Burst:
    burst = Burst(members=list(members))
    texts = [_norm(m.text) for m in members if _norm(m.text)]
    if len(texts) < 2:
        burst.kind = LOOSE
        return burst

    if any(_is_distinct_dialogue_break(a, b, fps, cfg_grouping or {}) for a, b in zip(members, members[1:])):
        burst.kind = LOOSE
        return burst

    # ── Stages: "我" (0.6 s) then "我不知道" (0.8 s) are seen separately; not a burst ──
    # A burst is made of 1-3 frame flashes. If two consecutive lines each last >= 0.4 s, the
    # viewer sees distinct lines, and merging them loses one and stretches the other.
    if any(is_stage_pair(a, b, stage_frames) for a, b in zip(members, members[1:])):
        burst.kind = LOOSE
        return burst

    # ── Clear: one member contains all others ────────────────────────────────
    longest = max(texts, key=len)
    if all(t in longest for t in texts):
        burst.kind = AUTO
        burst.reason = "one reading contains all the others"
        return burst

    # ── Clear: readings are similar enough to merge ──────────────────────────
    if all(_ratio(a, b) > merge_threshold for a, b in zip(texts, texts[1:])):
        burst.kind = AUTO
        burst.reason = "the readings are nearly identical"
        return burst

    # ── Ambiguous: short fragments sharing characters ────────────────────────
    if all(len(t) <= short_len for t in texts) and _shares_chars(texts):
        burst.kind = SUGGEST
        burst.reason = "short consecutive fragments sharing characters"
        return burst

    # Short pieces with an out-of-language artifact are almost always a burst.
    junk = [t for t in texts if language.is_suspicious(t, profile)]
    if junk and len(texts) - len(junk) >= 1 and all(len(t) <= short_len * 2 for t in texts):
        burst.kind = SUGGEST
        burst.reason = "some fragments are not in the expected language"
        return burst

    burst.kind = LOOSE
    return burst


def _shares_chars(texts: list[str]) -> bool:
    """Return whether any pair of texts shares a character."""
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if set(a) & set(b):
                return True
    return False


# ── Choosing the text ────────────────────────────────────────────────────────
def pick_representative(burst: Burst, profile=None) -> ExtractedSub:
    """Choose the reading to retain. Never returns None if members exist."""
    members = burst.members
    if len(members) == 1:
        return members[0]

    # 1. Exclude readings not in the expected language so a stray "V" cannot win.
    #    If ALL are foreign, exclude none (it could be a legitimate sign).
    pool = members
    if profile is not None:
        clean = [m for m in members if language.belongs(m.text, profile)]
        if clean:
            pool = clean

    norm = {id(m): _norm(m.text) for m in pool}

    def score(sub: ExtractedSub) -> tuple:
        text = norm[id(sub)]
        contains = sum(1 for other in pool
                       if other is not sub and norm[id(other)] and norm[id(other)] in text)
        return (
            contains,                            # contains more partial readings
            len(text),                           # longer = fewer missing characters
            sub.confidence,                      # higher OCR confidence
            sub.frame_end - sub.frame_start,     # longer screen time
        )

    return max(pool, key=score)


# ── Apply and undo ───────────────────────────────────────────────────────────
def apply_group(burst: Burst, chosen: ExtractedSub | None = None,
                text: str | None = None) -> ExtractedSub:
    """Merge the burst into one line and return the survivor.

    The survivor spans the burst and takes the selected text; the remaining lines are
    marked as removed by grouping and can be restored.
    """
    survivor = chosen or pick_representative(burst)
    survivor.group_undo = {
        **survivor.snapshot(),
        "members": [id(m) for m in burst.members if m is not survivor],
    }
    survivor.frame_start = burst.frame_start
    survivor.frame_end = burst.frame_end
    if text is not None and text != survivor.text:
        survivor.set_manual(text)

    for member in burst.members:
        if member is not survivor:
            member.discard("grouped")
    return survivor


def ungroup(survivor: ExtractedSub, members: list[ExtractedSub]) -> None:
    """Undo what :func:`apply_group` did."""
    if survivor.group_undo:
        survivor.apply_snapshot(survivor.group_undo)
        survivor.group_undo = None
    for member in members:
        if member is not survivor and member.removed_by == "grouped":
            member.restore()


def group_all(subs: list[ExtractedSub], fps: float, cfg) -> tuple[int, list[Burst]]:
    """Apply clear bursts and return (grouped, pending suggestions)."""
    if not cfg.grouping.get("enabled", True):
        return 0, []

    profile = language.profile_of(cfg)
    bursts = find_bursts(subs, fps, cfg)
    applied = 0
    suggestions: list[Burst] = []

    for burst in bursts:
        if burst.kind == AUTO and cfg.grouping.get("auto_apply", True):
            apply_group(burst, pick_representative(burst, profile))
            applied += 1
        elif burst.kind in (AUTO, SUGGEST) and cfg.grouping.get("suggest", True):
            suggestions.append(burst)

    return applied, suggestions


def find_suggestions(subs: list[ExtractedSub], fps: float, cfg) -> list[Burst]:
    """Bursts pending review, without applying anything.

    Used on session recovery: already-applied groups do not reappear because
    ``find_bursts`` ignores deleted lines, leaving only ambiguous bursts.
    """
    if not cfg.grouping.get("enabled", True) or not cfg.grouping.get("suggest", True):
        return []
    return find_bursts(subs, fps, cfg)


# ── Helpers ──────────────────────────────────────────────────────────────────
def _norm(text: str) -> str:
    """Remove spaces, which OCR inserts or drops arbitrarily."""
    return "".join((text or "").split())


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0
