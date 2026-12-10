from __future__ import annotations
from typing import List
from dataclasses import dataclass
from thefuzz import fuzz

from .paddle_runner import normalize_output
from .postprocess import fold

def _foreign_only(text: str, profile) -> bool:
    """True if the text has letters and NONE belongs to the expected script (digits do not count)."""
    from qiroocr.cleanup.language import is_neutral, script_of
    letters = [c for c in (text or "") if not is_neutral(c)]
    return bool(letters) and all(script_of(c) not in profile for c in letters)


def _drop_scene_text(rows: list, profile, conf_threshold: float) -> list:
    """Drop boxes whose letters are all of another script, unless they sit between two subtitle boxes."""
    def extent(box):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        return min(xs), max(xs), min(ys), max(ys)

    foreign = [_foreign_only(r[1][0], profile) for r in rows]
    if not any(foreign):
        return rows
    anchors = [extent(r[0]) for r, f in zip(rows, foreign) if not f and r[1][1] >= conf_threshold]
    kept = []
    for row, is_foreign in zip(rows, foreign):
        if is_foreign:
            x0, x1, y0, y1 = extent(row[0])
            height = max(1.0, y1 - y0)
            same_line = [a for a in anchors if min(y1, a[3]) - max(y0, a[2]) >= 0.5 * height]
            left = any(a[1] <= x0 + 0.5 * height for a in same_line)
            right = any(a[0] >= x1 - 0.5 * height for a in same_line)
            if not (left and right):
                continue
        kept.append(row)
    return kept


@dataclass
class PredictedText:
    __slots__ = 'bounding_box', 'confidence', 'text'
    bounding_box: list
    confidence: float
    text: str


class PredictedFrames:
    start_index: int  # 0-based index of the frame
    end_index: int
    words: List[PredictedText]
    confidence: float  # total confidence of all words
    text: str

    def __init__(self, index: int, pred_data: list[list], conf_threshold: float, profile=None):
        pred_data = normalize_output(pred_data)

        self.start_index = index
        self.end_index = index
        self.lines = []

        total_conf = 0
        word_count = 0
        current_line = []
        current_line_max_y = None
        # Scene text (a sign, a "TSINBIRD" can) read inside the zone: if all of its letters
        # belong to another script than the expected one and it is not between two words of the
        # subtitle ("18点 SVIP 更新"), it is not part of it. Dropping it here stops it from sticking
        # to the real line ("我说 TS") or hiding it ("TS").
        rows = [l for l in pred_data[0] if len(l) >= 2]
        if profile:
            rows = _drop_scene_text(rows, profile, conf_threshold)
        for l in rows:
            bounding_box = l[0]
            text = l[1][0]
            conf = l[1][1]

            # word predictions with low confidence will be filtered out
            if conf >= conf_threshold:
                total_conf += conf
                word_count += 1

                # add word to current line or create a new line
                max_y = max(bounding_box[0][1], bounding_box[1][1], bounding_box[2][1], bounding_box[3][1])

                if current_line_max_y is None:
                    current_line_max_y = max_y
                    current_line.append(PredictedText(bounding_box, conf, text))
                else:
                    min_y = min(bounding_box[0][1], bounding_box[1][1], bounding_box[2][1], bounding_box[3][1])
                    height = max_y - min_y
                    height_overlap_allowance = height * 0.1
                    if min_y >= current_line_max_y - height_overlap_allowance: # new line
                        self.lines.append(current_line)
                        current_line = [PredictedText(bounding_box, conf, text)]
                        current_line_max_y = max_y
                    else:
                        current_line.append(PredictedText(bounding_box, conf, text))
                        current_line_max_y = max(current_line_max_y, max_y)

        if len(current_line) > 0:
            self.lines.append(current_line)
        if self.lines:
            self.confidence = total_conf/word_count
            for line in self.lines:
                line.sort(key=lambda word: word.bounding_box[0][0])
        elif len(pred_data[0]) == 0:
            self.confidence = 100
        else:
            self.confidence = 0
        self.text = '\n'.join(' '.join(word.text for word in line) for line in self.lines)

    def is_similar_to(self, other: PredictedFrames, threshold=70) -> bool:
        return fuzz.partial_ratio(self.text, other.text) >= threshold


class PredictedSubtitle:
    frames: List[PredictedFrames]
    sim_threshold: int
    text: str

    def __init__(self, frames: List[PredictedFrames], sim_threshold: int):
        self.frames = [f for f in frames if f.confidence > 0]
        self.frames.sort(key=lambda frame: frame.start_index)
        self.sim_threshold = sim_threshold

        if self.frames:
            # Choose the highest-confidence reading among those lasting at least half as many
            # frames as the longest, so a brief fade flash cannot beat the sustained line.
            spans: dict[str, int] = {}
            for f in self.frames:
                spans[f.text] = spans.get(f.text, 0) + f.end_index - f.start_index + 1
            longest = max(spans.values())
            self.text = max((f for f in self.frames if spans[f.text] * 2 >= longest),
                            key=lambda f: f.confidence).text
        else:
            self.text = ''

    @property
    def index_start(self) -> int:
        if self.frames:
            return self.frames[0].start_index
        return 0

    @property
    def index_end(self) -> int:
        if self.frames:
            return self.frames[-1].end_index
        return 0

    def is_similar_to(self, other: PredictedSubtitle) -> bool:
        # Fold traditional -> simplified: 沒完沒了 and 没完没了 are the same line read two ways.
        return fuzz.partial_ratio(fold(self.text.replace(' ', '')), fold(other.text.replace(' ', ''))) >= self.sim_threshold

    def __repr__(self):
        return '{} - {}. {}'.format(self.index_start, self.index_end, self.text)
