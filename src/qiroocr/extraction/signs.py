"""Track spatial text outside dialogue detections without merging repeated signs."""
from difflib import SequenceMatcher
import math
from qiroocr.models import ExtractedSub, StyleSpec, Zone

SIGN_ZONE = "__automatic_signs__"


def sign_zone(width, height):
    return Zone(id=SIGN_ZONE, name="Automatic signs", x=0, y=0, w=width, h=height,
                style=StyleSpec(name="Signs", alignment=7))


def rect(poly):
    xs, ys = zip(*poly)
    return min(xs), min(ys), max(xs), max(ys)


def overlap(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x1-x0)*max(0, y1-y0)
    union = max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)
    return intersection/union


def _is_vert(b) -> bool:
    bw = b[2] - b[0]
    bh = b[3] - b[1]
    return bh > bw * 1.25


def _should_group(a, b) -> bool:
    wa, ha = max(1.0, a[2] - a[0]), max(1.0, a[3] - a[1])
    wb, hb = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    va, vb = _is_vert(a), _is_vert(b)
    if va and vb:
        v_ov = min(a[3], b[3]) - max(a[1], b[1])
        top_aligned = abs(a[1] - b[1]) <= 0.8 * max(wa, wb)
        bot_aligned = abs(a[3] - b[3]) <= 0.8 * max(wa, wb)
        gap_x = max(0.0, b[0] - a[2], a[0] - b[2])
        return (v_ov >= 0.25 * min(ha, hb) or top_aligned or bot_aligned) and gap_x <= 2.4 * max(wa, wb)
    if not va and not vb:
        v_ov = min(a[3], b[3]) - max(a[1], b[1])
        gap_x = max(0.0, b[0] - a[2], a[0] - b[2])
        cy_diff = abs(((a[1] + a[3]) * 0.5) - ((b[1] + b[3]) * 0.5))
        if v_ov >= 0.5 * min(ha, hb) and gap_x <= 1.4 * max(ha, hb) and min(ha, hb) >= 0.65 * max(ha, hb) and cy_diff <= 0.28 * max(ha, hb):
            return True
    width = min(wa, wb)
    horizontal = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(ha, hb)
    top_box, bot_box = (a, b) if a[1] <= b[1] else (b, a)
    v_gap = bot_box[1] - top_box[3]
    return horizontal >= width * 0.4 and -0.2 * height <= v_gap <= height * 1.5


def _order_group(rows):
    if len(rows) <= 1:
        return list(rows)
    bounds_list = [(rect(r[0]), r) for r in rows]
    vert_count = sum(1 for b, _ in bounds_list if _is_vert(b))
    if vert_count * 2 >= len(bounds_list):
        def _col_size(b):
            return (b[2] - b[0]) if _is_vert(b) else (b[3] - b[1])
        # Genuinely wider/larger column (>= 1.18x) first; similar sizes right-to-left.
        max_col = max(_col_size(b) for b, _ in bounds_list)
        return [
            r
            for _, r in sorted(
                bounds_list,
                key=lambda item: (
                    0 if _col_size(item[0]) * 1.18 >= max_col else 1,
                    -((item[0][0] + item[0][2]) * 0.5),
                    item[0][1],
                ),
            )
        ]
    # Group boxes on the same horizontal line (top-to-bottom, then left-to-right).
    sorted_by_y = sorted(bounds_list, key=lambda item: ((item[0][1] + item[0][3]) * 0.5, item[0][0]))
    lines = []
    for b, r in sorted_by_y:
        placed = False
        for line in lines:
            lb = line[0][0]
            ha, hb = max(1.0, lb[3] - lb[1]), max(1.0, b[3] - b[1])
            cy_diff = abs(((lb[1] + lb[3]) * 0.5) - ((b[1] + b[3]) * 0.5))
            if cy_diff <= 0.35 * max(ha, hb) and not (_is_vert(lb) and _is_vert(b)):
                line.append((b, r))
                placed = True
                break
        if not placed:
            lines.append([(b, r)])
    ordered_rows = []
    for line in lines:
        line.sort(key=lambda item: item[0][0])
        if len(line) == 1:
            ordered_rows.append(line[0][1])
        else:
            joined_text = " ".join(item[1][1][0].strip() for item in line if item[1][1][0].strip())
            avg_score = sum(item[1][1][1] for item in line) / len(line)
            merged_bounds = rect([p for item in line for p in item[1][0]])
            x0, y0, x1, y1 = merged_bounds
            merged_box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            ordered_rows.append((merged_box, (joined_text, avg_score)))
    return ordered_rows


def _join_lines(rows):
    """Connected components of sign text (stacked horizontal, same line, or vertical columns)."""
    n = len(rows)
    if n <= 1:
        return [list(rows)] if n == 1 else []
    bounds = [rect(r[0]) for r in rows]
    visited = [False] * n
    groups = []
    for start in range(n):
        if visited[start]:
            continue
        queue = [start]
        visited[start] = True
        comp = []
        while queue:
            cur = queue.pop(0)
            comp.append(rows[cur])
            for nxt in range(n):
                if not visited[nxt] and _should_group(bounds[cur], bounds[nxt]):
                    visited[nxt] = True
                    queue.append(nxt)
        groups.append(_order_group(comp))
    return groups


def format_card_lines(group) -> tuple[str, bool]:
    """Format a sign group, returning ``(text, has_description)``."""
    items = [(rect(box), (text or "").strip()) for box, (text, _) in group if (text or "").strip()]
    if not items:
        return "", False
    if len(items) == 1:
        return items[0][1], False

    def _font_px(b):
        return (b[2] - b[0]) if _is_vert(b) else (b[3] - b[1])

    sizes = [_font_px(b) for b, _ in items]
    vert_all = all(_is_vert(b) for b, _ in items)
    primary = sizes[0]
    secondary_max = max(sizes[1:])
    if primary >= 1.18 * secondary_max or (vert_all and len(items) >= 2):
        title = items[0][1]
        if len(items) > 2 and all(_is_vert(b) for b, _ in items[1:]):
            # Multiple small sub-columns (e.g., "天尊初期 五大天王"): join with spaces.
            desc = " ".join(txt for _, txt in items[1:])
        else:
            desc = "\n".join(txt for _, txt in items[1:])
        return f"{title}\n{desc}", True
    return "\n".join(txt for _, txt in items), False


def boxes_for(sub, frame):
    points=[p for p in sub.track if "boxes" in p]
    if not points: return sub.boxes
    point=points[0]
    for candidate in points:
        if candidate["frame"]<=frame:point=candidate
    return point["boxes"]


def _last_bounds(sub):
    return rect([p for box in boxes_for(sub,sub.frame_end) for p in box])


def _compatible(first,second):
    a,b=first.replace("\n",""),second.replace("\n","")
    return SequenceMatcher(None,a,b).ratio()>.85 or (min(len(a),len(b))>=1 and (a in b or b in a))


def _spatial(sub, bounds, text):
    prior=_last_bounds(sub)
    if overlap(prior,bounds)>.25: return True
    a,b=sub.text.replace("\n",""),text.replace("\n","")
    if a==b or not (a in b or b in a): return False
    intersection=max(0,min(prior[2],bounds[2])-max(prior[0],bounds[0]))*max(0,min(prior[3],bounds[3])-max(prior[1],bounds[1]))
    smaller=min((prior[2]-prior[0])*(prior[3]-prior[1]),(bounds[2]-bounds[0])*(bounds[3]-bounds[1]))
    return intersection/max(1,smaller)>.8


def _patch(image,bounds):
    if image is None: return None
    import cv2
    x0,y0,x1,y1=map(int,bounds)
    h, w = image.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    if hasattr(image, "luma"):
        gray = image.luma(cx0, cy0, cx1, cy1)
        if gray is None or gray.size == 0:
            return None
        return cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    crop=image[cy0:cy1,cx0:cx1]
    if crop.size==0:return None
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray,(16,16),interpolation=cv2.INTER_AREA)


def _visually_stable(sub,image):
    import numpy as np
    prior=sub.validation.get("visual_patch")
    current=_patch(image,_last_bounds(sub))
    return prior is not None and current is not None and np.abs(current.astype(float)-np.asarray(prior)).mean()<=8


class SignTracker:
    def __init__(self, cfg, previous=None):
        self.cfg = cfg
        self.subs = list(previous or [])

    def process(self, index, rows, excluded, image=None):
        candidates = []
        for box, (text, score) in rows:
            if not text.strip() or score < float(self.cfg.get("min_confidence", .75)):continue
            bounds = rect(box)
            if any(overlap(bounds,r["bounds"] if isinstance(r,dict) else r)>.45 and (not isinstance(r,dict) or SequenceMatcher(None,text,r["text"]).ratio()>.8) for r in excluded):continue
            candidates.append((box, (text, score)))
        matched = set()
        for group in _join_lines(candidates):
            boxes = [row[0] for row in group]
            text, has_desc = format_card_lines(group)
            score = sum(row[1][1] for row in group)/len(group)
            bounds = rect([p for box in boxes for p in box])
            gap=max(int(self.cfg.get("track_gap_frames",2)),int(self.cfg.get("scan_every_frames",1)))
            matches = [s for s in self.subs if id(s) not in matched and not s.deleted
                       and 0<=index-s.frame_end and (index-s.frame_end<=gap or index-s.frame_end<=8 and _visually_stable(s,image)) and _spatial(s,bounds,text)
                       and _compatible(s.text,text)]
            if matches:
                sub = max(matches,key=lambda s:s.frame_end)
                old_bounds=_last_bounds(sub)
                # Losing a glyph must not shrink the tracked sign or erase a longer reading.
                partial=len(text.replace("\n",""))<len(sub.text.replace("\n","")) and text.replace("\n","") in sub.text.replace("\n","")
                if partial:
                    bounds=old_bounds;boxes=boxes_for(sub,sub.frame_end)
                sub.frame_end=index
                if text not in [c["text"] for c in sub.candidates]:
                    sub.candidates.append({"text":text,"frame":index,"confidence":score})
                longer=len(text.replace("\n",""))>len(sub.text.replace("\n","")) and sub.text.replace("\n","") in text.replace("\n","")
                if not sub.edited and (longer or (not partial and score>sub.confidence)):
                    sub.text=sub.paddle_text=text;sub.best_frame=index;sub.confidence=score;sub.boxes=boxes
                    if has_desc:
                        sub.validation["sign_desc"] = True
            else:
                sub=ExtractedSub(SIGN_ZONE,"Automatic signs","Signs",index,index,text,score,index,
                                 boxes=boxes,event_kind="sign",position=[bounds[0],bounds[1]],
                                 candidates=[{"text":text,"frame":index,"confidence":score}],
                                 validation={"sign_desc": True} if has_desc else {})
                self.subs.append(sub)
            if not sub.edited: infer_layout(sub,boxes)
            patch=_patch(image,bounds)
            if patch is not None: sub.validation["visual_patch"]=patch.tolist()
            matched.add(id(sub))
            if not sub.track or abs(sub.track[-1]["x"]-bounds[0])+abs(sub.track[-1]["y"]-bounds[1])>2 or sub.track[-1].get("boxes")!=boxes:
                sub.track.append({"frame":index,"x":bounds[0],"y":bounds[1],"boxes":boxes,"angle":-math.degrees(math.atan2(boxes[0][1][1]-boxes[0][0][1],boxes[0][1][0]-boxes[0][0][0]))})


def infer_layout(sub,boxes=None):
    boxes=boxes or sub.boxes
    if not boxes:return
    bounds=rect([p for box in boxes for p in box])
    heights=[rect(box)[3]-rect(box)[1] for box in boxes]
    vertical=all(rect(box)[3]-rect(box)[1]>(rect(box)[2]-rect(box)[0])*1.8 for box in boxes)
    angle=-math.degrees(math.atan2(boxes[0][1][1]-boxes[0][0][1],boxes[0][1][0]-boxes[0][0][0]))
    if vertical and abs(angle)<30 and len(sub.text.replace("\n",""))>1:
        sub.writing_mode="vertical"
        sub.font_size=max(14,min(120,(bounds[3]-bounds[1])/len(sub.text.replace("\n",""))*.9))
    elif not sub.font_size:sub.font_size=max(14,min(120,min(heights)*.9))
