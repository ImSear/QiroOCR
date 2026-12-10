"""Write plain SRT and ASS output with a distinct style per zone.

ASS is generated manually (without pysubs2) because the required format is small
and adds no extra dependency to the environment.
"""
from __future__ import annotations

import os
from pathlib import Path

from qiroocr import APP_NAME
from qiroocr.extraction import time_utils as vc_utils

from qiroocr.models import ExtractedSub, StyleSpec, Zone

_ASS_STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
    "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
_ASS_EVENT_FORMAT = (
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
)


# ── Output paths ─────────────────────────────────────────────────────────────
def resolve_output_base(video_path: str, output_cfg: dict) -> Path:
    """Return the extensionless path for SRT and/or ASS output."""
    video = Path(video_path)
    if output_cfg.get("save_in_video_dir", True) or not output_cfg.get("output_dir"):
        return video.with_suffix("")
    out_dir = Path(output_cfg["output_dir"])
    return out_dir / video.stem


# ── SRT ──────────────────────────────────────────────────────────────────────
def exportable(subs: list[ExtractedSub]) -> list[ExtractedSub]:
    """Return non-deleted, non-empty lines sorted by time.

    Discarded lines (language cleanup or grouping) stay in memory so the table
    can display and restore them; they are simply omitted when writing files.
    """
    kept = [s for s in subs if not s.deleted and s.text.strip()]
    return sorted(kept, key=lambda s: (s.frame_start, s.frame_end))


def write_srt(path: str | os.PathLike, subs: list[ExtractedSub], fps: float) -> int:
    """Write subtitles from all zones in time order."""
    ordered = exportable(subs)
    target=Path(path)
    temporary=target.with_suffix(target.suffix+".tmp")
    with temporary.open("w",encoding="utf-8") as f:
        for i, sub in enumerate(ordered, start=1):
            start = vc_utils.srt_time(sub.start_seconds(fps))
            # The end is exclusive: same convention as videocr (index_end + 1).
            end = vc_utils.srt_time(sub.end_seconds(fps))
            text="\n".join(line for line in sub.text.replace("\r\n","\n").replace("\r","\n").split("\n") if line.strip())
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
    temporary.replace(target)
    return len(ordered)


# ── ASS ──────────────────────────────────────────────────────────────────────
def build_style_table(zones: list[Zone]) -> dict[str, StyleSpec]:
    """Build one uniquely named ASS style per zone (ASS forbids duplicate names)."""
    table: dict[str, StyleSpec] = {}
    used: set[str] = set()
    for zone in zones:
        style = StyleSpec.from_dict(zone.style.to_dict())
        base = style.ass_name()
        name = base
        i = 2
        while name in used:
            name = f"{base}{i}"
            i += 1
        style.name = name
        used.add(name)
        table[zone.id] = style
    return table


def write_ass(
    path: str | os.PathLike,
    subs: list[ExtractedSub],
    zones: list[Zone],
    fps: float,
    width: int,
    height: int,
    video_path: str | None = None,
    title: str | None = None,
    sign_style: StyleSpec | None = None,
    sign_format: str = "simple",
    desc_fs: int = 40,
    times: list[float] | None = None,
) -> int:
    """Write an ASS file with ``[V4+ Styles]`` populated from zones (and sign style).

    ``sign_format``: ``simple`` = one line per sign with ``{\\an1}``/``{\\an2}``, ``{\\pos}``
    only when another sign overlaps in time, and description after ``\\N{\\fsN}``;
    ``exact`` = OCR-measured position, rotation, and size, split into segments if moving.
    """
    styles = build_style_table(zones)
    fallback = StyleSpec()
    ordered = exportable(subs)

    lines: list[str] = [
        "[Script Info]",
        f"; {APP_NAME}",
        f"Title: {title or (Path(video_path).stem if video_path else 'Subtitles')}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
    ]

    if video_path:
        # Aegisub opens the video automatically when loading the ASS file.
        lines += [
            "[Aegisub Project Garbage]",
            f"Video File: {video_path}",
            f"Audio File: {video_path}",
            "",
        ]

    lines += ["[V4+ Styles]", _ASS_STYLE_FORMAT]
    if styles:
        lines += [styles[zid].ass_line() for zid in styles]
    else:
        lines.append(fallback.ass_line())
    sign_style = StyleSpec.from_dict(sign_style.to_dict()) if sign_style else StyleSpec(name="Names", alignment=2)
    if any(sub.event_kind == "sign" for sub in ordered):
        used = {s.ass_name() for s in styles.values()}
        base, i = sign_style.ass_name(), 2
        while sign_style.ass_name() in used:      # ASS style names must be unique.
            sign_style.name = f"{base}{i}"
            i += 1
        lines.append(sign_style.ass_line())
    lines += ["", "[Events]", _ASS_EVENT_FORMAT]
    signs = [s for s in ordered if s.event_kind == "sign"]

    def bound(frame: int, seconds: float) -> float:
        return ass_boundary(frame, seconds, fps, times)

    for sub in ordered:
        style = styles.get(sub.zone_id)
        name = style.ass_name() if style else (sub.style_name or fallback.ass_name())
        if sub.event_kind == "sign": name = sign_style.ass_name()
        start = _ass_time(bound(sub.frame_start, sub.start_seconds(fps)))
        end = _ass_time(bound(sub.frame_end + 1, sub.end_seconds(fps)))
        visible="\n".join(c for c in sub.text if not c.isspace()) if sub.writing_mode=="vertical" else sub.text
        text = _ass_text(visible)
        if sub.event_kind == "sign" and sign_format == "simple":
            lines.append(f"Dialogue: 0,{start},{end},{name},,0,0,0,,{_simple_sign(sub, signs, fps, width, desc_fs)}")
        elif sub.event_kind == "sign" and sub.position:
            original_track=sorted(sub.track,key=lambda p:p["frame"])
            seed=next((p for p in reversed(original_track) if p["frame"]<=sub.frame_start),None)
            seed=dict(seed or {"x":sub.position[0],"y":sub.position[1]})
            seed.update(frame=sub.frame_start,time=sub.start_seconds(fps))
            track=[seed,*[dict(p) for p in original_track if sub.frame_start<p["frame"]<=sub.frame_end]]
            # Piecewise positions preserve nonlinear motion without duplicating SRT text.
            for i, point in enumerate(track):
                first = max(sub.frame_start, point["frame"])
                last = min(sub.frame_end+1, track[i+1]["frame"] if i+1<len(track) else sub.frame_end+1)
                if last<=first: continue
                duration = sub.end_seconds(fps)-sub.start_seconds(fps)
                def stamp(frame):
                    if frame == sub.frame_start: return bound(frame, sub.start_seconds(fps))
                    if frame == sub.frame_end+1: return bound(frame, sub.end_seconds(fps))
                    exact = next((p.get("time") for p in track if p["frame"] == frame), None)
                    if exact is not None: return bound(frame, exact)
                    return sub.start_seconds(fps)+(frame-sub.frame_start)/max(1,sub.frame_end+1-sub.frame_start)*duration
                tag = "{\\an7\\pos(" + f"{point['x']:.2f},{point['y']:.2f}" + ")\\frz" + f"{point.get('angle',0):.2f}" + "}"
                if sub.font_size: tag=tag[:-1]+f"\\fs{sub.font_size:.2f}"+"}"
                lines.append(f"Dialogue: 1,{_ass_time(stamp(first))},{_ass_time(stamp(last))},{name},,0,0,0,,{tag}{text}")
        else:
            lines.append(f"Dialogue: 0,{start},{end},{name},,0,0,0,,{text}")

    target=Path(path)
    temporary=target.with_suffix(target.suffix+".tmp")
    with temporary.open("w",encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")
    temporary.replace(target)
    return len(ordered)


def _cjk(ch: str) -> bool:
    return "㐀" <= ch <= "鿿" or "豈" <= ch <= "﫿" or "　" <= ch <= "〿" or "＀" <= ch <= "￯"


def one_line(text: str) -> str:
    """Join lines, omitting spaces between adjacent CJK characters (signs go on one line)."""
    out = ""
    for part in (p.strip() for p in str(text or "").replace("\\N", "\n").split("\n")):
        if not part:
            continue
        out += part if not out or (_cjk(out[-1]) and _cjk(part[0])) else " " + part
    return out


def has_chinese(text: str) -> bool:
    return any("㐀" <= c <= "鿿" or "豈" <= c <= "﫿" for c in str(text or ""))


def chinese_part(text: str) -> str:
    """Remove Latin words from Chinese text; digits stay. Leave text without Chinese unchanged."""
    import re
    if not has_chinese(text):
        return text
    lines = []
    for line in str(text).split("\n"):
        line = re.sub(r"[A-Za-z][A-Za-z0-9'’.\-]*(?:\s+[A-Za-z][A-Za-z0-9'’.\-]*)*", " ", line)
        lines.append(re.sub(r"\s{2,}", " ", line).strip(" -·:|"))
    return "\n".join(l for l in lines if l)


def _sign_bounds(sub: ExtractedSub) -> tuple[float, float, float, float] | None:
    points = [p for box in sub.boxes or [] for p in box]
    if not points:
        return None
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    x1, y1 = max(p[0] for p in points), max(p[1] for p in points)
    if sub.position:                    # Boxes may use crop coordinates.
        dx, dy = float(sub.position[0]) - x0, float(sub.position[1]) - y0
        if abs(dx) > 1 or abs(dy) > 1:
            x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
    return x0, y0, x1, y1


def _simple_sign(sub: ExtractedSub, signs: list[ExtractedSub], fps: float, width: int, desc_fs: int) -> str:
    """``{\\an2}title`` or ``{\\an7\\pos(x,y)}title\\N{\\fs40}description`` (``Names`` style convention)."""
    lines = [line for line in (sub.text or "").replace("\r", "").split("\n") if line.strip()]
    if sub.validation.get("sign_desc") and len(lines) > 1:
        body = _ass_text(one_line(lines[0])) + f"\\N{{\\fs{int(desc_fs)}}}" + _ass_text(one_line("\n".join(lines[1:])))
    else:
        body = _ass_text(one_line("\n".join(lines)))
    bounds = _sign_bounds(sub)
    saved_align = sub.validation.get("sign_align")
    if isinstance(saved_align, int) and 1 <= saved_align <= 9 and bounds:
        col = (saved_align - 1) % 3
        row = (saved_align - 1) // 3
        x = bounds[0] if col == 0 else (bounds[2] if col == 2 else (bounds[0] + bounds[2]) * 0.5)
        y = bounds[3] if row == 0 else (bounds[1] if row == 2 else (bounds[1] + bounds[3]) * 0.5)
        return f"{{\\an{saved_align}\\pos({x:.0f},{y:.0f})}}{body}"
    align = 1
    if bounds and abs((bounds[0] + bounds[2]) / 2 - width / 2) <= width * 0.15:
        align = 2                       # Centered on screen.
    start, end = sub.start_seconds(fps), sub.end_seconds(fps)
    shared = any(o is not sub and o.start_seconds(fps) < end and start < o.end_seconds(fps) for o in signs)
    if shared and bounds:               # Position simultaneous signs separately.
        x = bounds[0] if align == 1 else (bounds[0] + bounds[2]) / 2
        return f"{{\\an{align}\\pos({x:.0f},{bounds[3]:.0f})}}{body}"
    return f"{{\\an{align}}}{body}"


def ass_boundary(frame: int, seconds: float, fps: float, times: list[float] | None = None) -> float:
    """Return the ASS boundary halfway between this frame and the previous one.

    A midpoint avoids rounding a boundary onto the next frame in Aegisub (due to
    centiseconds or player timebase rounding, which makes a subtitle appear one frame
    late). ``times`` holds frame timestamps for variable-frame-rate video; otherwise
    half a frame at ``fps`` is used."""
    if frame <= 0:
        return seconds
    if times is not None and 0 < frame < len(times):
        return (times[frame - 1] + times[frame]) / 2
    if times is not None:
        return seconds              # After the last frame, use the video boundary.
    return seconds - 0.5 / fps if fps else seconds


def _ass_time(seconds: float) -> str:
    """Format ASS time in centiseconds with an unpadded hour (``h:mm:ss.cc``)."""
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{c:02d}"


def _ass_text(text: str) -> str:
    """Encode line breaks as ``\\N`` within a single ASS event line."""
    text=(text or "").replace("\r\n","\n").replace("\r","\n")
    # Neutralize control sequences in OCR text; native positioning tags are emitted separately.
    text=text.replace("\\","\\\u200b").replace("{","\\{{}")
    return text.replace("\n","\\N").strip()
