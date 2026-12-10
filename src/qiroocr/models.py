"""Data models for styles, zones, presets, and extracted subtitles.

Dataclasses serialize configuration to and from dictionaries for JSON storage.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

# Colors assigned to new zones, taken from the QiroOCR brand palette.
ZONE_COLORS = [
    "#f0b429",  # amber
    "#5cc489",  # green
    "#6cb4ee",  # sky
    "#ff7a59",  # coral
    "#b18cf5",  # violet
    "#f06a9a",  # rose
]

# ASS numpad alignments: 1-3 bottom, 4-6 middle, 7-9 top.
ALIGNMENTS = {
    1: "Bottom left",
    2: "Bottom center",
    3: "Bottom right",
    4: "Middle left",
    5: "Middle center",
    6: "Middle right",
    7: "Top left",
    8: "Top center",
    9: "Top right",
}


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def parse_time(text: str) -> float:
    """Convert ``HH:MM:SS`` or ``MM:SS`` to seconds; invalid input becomes zero."""
    parts = str(text or "").strip().split(":")
    try:
        values = [float(p) for p in parts]
    except ValueError:
        return 0
    if len(values) == 3:
        return values[0] * 3600 + values[1] * 60 + values[2]
    if len(values) == 2:
        return values[0] * 60 + values[1]
    return values[0] if values else 0


def format_time(seconds: float) -> str:
    total = max(0, round(seconds * 1000))
    h, rem = divmod(total, 3600000)
    m, rem = divmod(rem, 60000)
    sec, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d}" + (f".{ms:03d}" if ms else "")


def normalize_ranges(ranges: list) -> list[tuple[str, str]]:
    """Sort non-empty intervals by start and merge overlaps.

    Merging prevents duplicate OCR over the same frames. An empty end means
    the end of the video.
    """
    parsed: list[tuple[float, float | None]] = []
    for item in ranges or []:
        if isinstance(item, dict):
            start_txt, end_txt = item.get("start"), item.get("end")
        else:
            start_txt, end_txt = item
        start = parse_time(start_txt)
        end = parse_time(end_txt) if str(end_txt or "").strip() else None
        if end is not None and end <= start:
            continue                      # Ignore empty or reversed intervals.
        parsed.append((start, end))

    if not parsed:
        return [("00:00:00", "")]

    parsed.sort(key=lambda r: r[0])
    merged: list[tuple[float, float | None]] = [parsed[0]]
    for start, end in parsed[1:]:
        last_start, last_end = merged[-1]
        if last_end is None:
            # Only the last interval can remain open; close earlier ones at the next start.
            if start > last_start:
                merged[-1] = (last_start, start)
                merged.append((start, end))
            continue
        if start <= last_end:
            merged[-1] = (last_start, None if end is None else max(last_end, end))
        else:
            merged.append((start, end))

    return [(format_time(a), "" if b is None else format_time(b)) for a, b in merged]


def style_name_from(zone_name: str) -> str:
    """Derive a style name from the zone name without commas or unusual characters."""
    cleaned = "".join(c for c in (zone_name or "") if c.isalnum() or c in " _-").strip()
    return cleaned.replace(" ", "") or "Style"


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert ``#RRGGBB`` to ASS ``&HAABBGGRR``."""
    s = (hex_color or "#FFFFFF").lstrip("#")
    if len(s) == 3:  # Short form, e.g. #FFF.
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        s = "FFFFFF"
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        r = g = b = 255
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def ass_color_to_hex(value: str) -> tuple[str, int]:
    """Convert ASS ``&HAABBGGRR`` to (``#RRGGBB``, alpha), including short forms."""
    s = str(value or "").strip().lstrip("&").lstrip("Hh").rstrip("&")
    try:
        raw = int(s, 16)
    except ValueError:
        return "#FFFFFF", 0
    b = (raw >> 16) & 0xFF
    g = (raw >> 8) & 0xFF
    r = raw & 0xFF
    a = (raw >> 24) & 0xFF
    return f"#{r:02X}{g:02X}{b:02X}", a


# Internal compatibility.
_hex_to_ass_color = hex_to_ass_color


# ── Style ────────────────────────────────────────────────────────────────────
@dataclass
class StyleSpec:
    """An ASS ``[V4+ Styles]`` style.

    Preserve all 23 fields so imported Aegisub styles retain fields not edited here.
    """

    name: str = "Dialogo"
    font: str = "Arial"
    size: int = 60
    bold: bool = False
    italic: bool = False
    primary: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline: float = 3.0
    shadow: float = 1.0
    alignment: int = 2
    margin_l: int = 20
    margin_r: int = 20
    margin_v: int = 40
    # Fields preserved as-is.
    secondary: str = "#FFFFFF"
    back_color: str = "#000000"
    primary_alpha: int = 0
    secondary_alpha: int = 0
    outline_alpha: int = 0
    back_alpha: int = 0
    underline: bool = False
    strikeout: bool = False
    scale_x: float = 100.0
    scale_y: float = 100.0
    spacing: float = 0.0
    angle: float = 0.0
    border_style: int = 1
    encoding: int = 1

    _EXTRA = (
        "secondary",
        "back_color",
        "primary_alpha",
        "secondary_alpha",
        "outline_alpha",
        "back_alpha",
        "underline",
        "strikeout",
        "scale_x",
        "scale_y",
        "spacing",
        "angle",
        "border_style",
        "encoding",
    )

    def to_dict(self) -> dict:
        data = {
            "name": self.name,
            "font": self.font,
            "size": self.size,
            "bold": self.bold,
            "italic": self.italic,
            "primary": self.primary,
            "outline_color": self.outline_color,
            "outline": self.outline,
            "shadow": self.shadow,
            "alignment": self.alignment,
            "margin_l": self.margin_l,
            "margin_r": self.margin_r,
            "margin_v": self.margin_v,
        }
        for key in self._EXTRA:
            data[key] = getattr(self, key)
        return data

    @classmethod
    def from_dict(cls, data: dict | None) -> "StyleSpec":
        data = data or {}
        s = cls()
        s.name = str(data.get("name", s.name)) or s.name
        s.font = str(data.get("font", s.font)) or s.font
        s.size = _int(data.get("size"), s.size, 1, 500)
        s.bold = bool(data.get("bold", s.bold))
        s.italic = bool(data.get("italic", s.italic))
        s.primary = str(data.get("primary", s.primary))
        s.outline_color = str(data.get("outline_color", s.outline_color))
        s.outline = _float(data.get("outline"), s.outline, 0, 20)
        s.shadow = _float(data.get("shadow"), s.shadow, 0, 20)
        s.alignment = _int(data.get("alignment"), s.alignment, 1, 9)
        s.margin_l = _int(data.get("margin_l"), s.margin_l, 0, 10000)
        s.margin_r = _int(data.get("margin_r"), s.margin_r, 0, 10000)
        s.margin_v = _int(data.get("margin_v"), s.margin_v, 0, 10000)

        s.secondary = str(data.get("secondary", s.secondary))
        s.back_color = str(data.get("back_color", s.back_color))
        s.primary_alpha = _int(data.get("primary_alpha"), 0, 0, 255)
        s.secondary_alpha = _int(data.get("secondary_alpha"), 0, 0, 255)
        s.outline_alpha = _int(data.get("outline_alpha"), 0, 0, 255)
        s.back_alpha = _int(data.get("back_alpha"), 0, 0, 255)
        s.underline = bool(data.get("underline", False))
        s.strikeout = bool(data.get("strikeout", False))
        s.scale_x = _float(data.get("scale_x"), 100.0, 0, 1000)
        s.scale_y = _float(data.get("scale_y"), 100.0, 0, 1000)
        s.spacing = _float(data.get("spacing"), 0.0, -100, 100)
        s.angle = _float(data.get("angle"), 0.0, -360, 360)
        s.border_style = _int(data.get("border_style"), 1, 1, 4)
        s.encoding = _int(data.get("encoding"), 1, 0, 255)
        return s

    def ass_name(self) -> str:
        """Sanitize a style name, which cannot contain commas in ASS."""
        return (self.name or "Dialogo").replace(",", " ").strip() or "Dialogo"

    def ass_line(self) -> str:
        """Return a complete ``Style:`` line for [V4+ Styles]."""
        return (
            f"Style: {self.ass_name()},{self.font},{_num(self.size)},"
            f"{hex_to_ass_color(self.primary, self.primary_alpha)},"
            f"{hex_to_ass_color(self.secondary, self.secondary_alpha)},"
            f"{hex_to_ass_color(self.outline_color, self.outline_alpha)},"
            f"{hex_to_ass_color(self.back_color, self.back_alpha)},"
            f"{-1 if self.bold else 0},{-1 if self.italic else 0},"
            f"{-1 if self.underline else 0},{-1 if self.strikeout else 0},"
            f"{_num(self.scale_x)},{_num(self.scale_y)},{_num(self.spacing)},"
            f"{_num(self.angle)},{self.border_style},"
            f"{_num(self.outline)},{_num(self.shadow)},{self.alignment},"
            f"{self.margin_l},{self.margin_r},{self.margin_v},{self.encoding}"
        )

    def summary(self) -> str:
        """Short description for lists and labels."""
        from qiroocr.i18n import tr

        bits = [self.font, str(self.size)]
        if self.bold:
            bits.append(tr("bold"))
        if self.italic:
            bits.append(tr("italic"))
        align = ALIGNMENTS.get(self.alignment, "")
        if align:
            bits.append(tr(align))
        return " · ".join(b for b in bits if b)


# ── Zone ─────────────────────────────────────────────────────────────────────
@dataclass
class Zone:
    """A frame rectangle passed to OCR with its own times and style."""

    id: str = field(default_factory=new_id)
    name: str = "Zone"
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    color: str = ZONE_COLORS[0]
    enabled: bool = True
    # When true, the zone inherits global time_start and time_end.
    use_global_time: bool = True
    time_start: str = "00:00:00"
    time_end: str = ""
    # Optional separate intervals; an empty list uses time_start and time_end.
    ranges: list = field(default_factory=list)
    # None inherits the corresponding global value.
    lang: str | None = None
    conf_threshold: int | None = None
    sim_threshold: int | None = None
    style: StyleSpec = field(default_factory=StyleSpec)
    # Keep the style name in sync until the user sets or imports a custom name.
    style_auto: bool = True

    # ── Name and style ───────────────────────────────────────────────────────
    def rename(self, new_name: str) -> None:
        """Rename the zone and update its automatic style name."""
        self.name = (new_name or "").strip() or "Zone"
        self.sync_style_name()

    def sync_style_name(self) -> bool:
        """Set the style name to the zone name; return whether it changed."""
        if not self.style_auto:
            return False
        wanted = style_name_from(self.name)
        if self.style.ass_name() == wanted:
            return False
        self.style.name = wanted
        return True

    def mark_style_custom(self) -> None:
        """Stop syncing the style name after a user selects it."""
        self.style_auto = self.style.ass_name() == style_name_from(self.name)

    # ── Settings inheritance ─────────────────────────────────────────────────
    def effective_times(self, global_cfg: dict) -> tuple[str, str]:
        """Return the enclosing range from the first start to the last end.

        Actual processing uses :meth:`effective_ranges` to preserve gaps.
        """
        ranges = self.effective_ranges(global_cfg)
        return ranges[0][0], ranges[-1][1]

    def effective_ranges(self, global_cfg: dict) -> list[tuple[str, str]]:
        """Return all processing intervals, sorted and without overlaps."""
        if self.use_global_time:
            return [
                (
                    global_cfg.get("time_start", "00:00:00") or "00:00:00",
                    global_cfg.get("time_end", "") or "",
                )
            ]
        if self.ranges:
            return normalize_ranges(self.ranges)
        return [(self.time_start or "00:00:00", self.time_end or "")]

    def set_ranges(self, ranges: list[tuple[str, str]], normalize: bool = True) -> None:
        """Set local intervals and keep time_start/time_end as their envelope.

        ``normalize=False`` preserves input while the panel is being edited;
        ``effective_ranges`` still normalizes intervals when reading them.
        """
        pairs = [(a, b) for a, b in ranges]
        if normalize:
            pairs = normalize_ranges([{"start": a, "end": b} for a, b in pairs])
        self.ranges = [{"start": a, "end": b} for a, b in pairs]
        if self.ranges:
            starts = [p[0] for p in pairs]
            ends = [p[1] for p in pairs]
            self.time_start = min(starts, key=parse_time)
            self.time_end = "" if any(not e for e in ends) else max(ends, key=parse_time)

    def effective(self, key: str, global_cfg: dict):
        """Return the zone value if set, otherwise the global value."""
        own = getattr(self, key, None)
        return global_cfg.get(key) if own in (None, "") else own

    def rect(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def is_valid(self) -> bool:
        return self.w > 0 and self.h > 0

    def clamped(self, video_w: int, video_h: int) -> tuple[int, int, int, int]:
        """Return the rectangle clipped to video bounds."""
        x = max(0, min(int(self.x), video_w))
        y = max(0, min(int(self.y), video_h))
        w = max(0, min(int(self.w), video_w - x))
        h = max(0, min(int(self.h), video_h - y))
        return x, y, w, h

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "color": self.color,
            "enabled": self.enabled,
            "rect": {"x": self.x, "y": self.y, "w": self.w, "h": self.h},
            "use_global_time": self.use_global_time,
            "time_start": self.time_start,
            "time_end": self.time_end,
            "ranges": [dict(r) for r in self.ranges],
            "lang": self.lang,
            "conf_threshold": self.conf_threshold,
            "sim_threshold": self.sim_threshold,
            "style": self.style.to_dict(),
            "style_auto": self.style_auto,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        data = data or {}
        rect = data.get("rect") or {}
        z = cls(
            id=str(data.get("id") or new_id()),
            name=str(data.get("name") or "Zone"),
            x=_int(rect.get("x"), 0, 0, 100000),
            y=_int(rect.get("y"), 0, 0, 100000),
            w=_int(rect.get("w"), 0, 0, 100000),
            h=_int(rect.get("h"), 0, 0, 100000),
            color=str(data.get("color") or ZONE_COLORS[0]),
            enabled=bool(data.get("enabled", True)),
            use_global_time=bool(data.get("use_global_time", True)),
            time_start=str(data.get("time_start") or "00:00:00"),
            time_end=str(data.get("time_end") or ""),
            ranges=[
                {
                    "start": str(r.get("start") or "00:00:00"),
                    "end": str(r.get("end") or ""),
                }
                for r in (data.get("ranges") or [])
                if isinstance(r, dict)
            ],
            style=StyleSpec.from_dict(data.get("style")),
        )
        z.lang = data.get("lang") or None
        z.conf_threshold = _opt_int(data.get("conf_threshold"), 0, 100)
        z.sim_threshold = _opt_int(data.get("sim_threshold"), 0, 100)
        z.style_auto = bool(data.get("style_auto", True))
        return z

    def copy_with_new_id(self, name: str | None = None) -> "Zone":
        clone = Zone.from_dict(self.to_dict())
        clone.id = new_id()
        clone.name = name or f"{self.name} (copy)"
        return clone


# ── Preset ───────────────────────────────────────────────────────────────────
@dataclass
class Preset:
    """Named collection of zones, typically one per series."""

    id: str = field(default_factory=new_id)
    name: str = "New preset"
    video_width: int = 0
    video_height: int = 0
    zones: list[Zone] = field(default_factory=list)
    # Style for automatic and Gemini signs; zones have their own styles.
    sign_style: StyleSpec = field(
        default_factory=lambda: StyleSpec(name="Names", alignment=2)
    )

    def enabled_zones(self) -> list[Zone]:
        return [z for z in self.zones if z.enabled and z.is_valid()]

    def zone_by_id(self, zone_id: str) -> Zone | None:
        return next((z for z in self.zones if z.id == zone_id), None)

    def next_color(self) -> str:
        used = {z.color for z in self.zones}
        for c in ZONE_COLORS:
            if c not in used:
                return c
        return ZONE_COLORS[len(self.zones) % len(ZONE_COLORS)]

    def unique_zone_name(self, base: str) -> str:
        existing = {z.name for z in self.zones}
        if base not in existing:
            return base
        i = 2
        while f"{base} {i}" in existing:
            i += 1
        return f"{base} {i}"

    def unique_style_name(self, base: str) -> str:
        existing = {z.style.ass_name() for z in self.zones}
        if base not in existing:
            return base
        i = 2
        while f"{base}{i}" in existing:
            i += 1
        return f"{base}{i}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "video_width": self.video_width,
            "video_height": self.video_height,
            "zones": [z.to_dict() for z in self.zones],
            "sign_style": self.sign_style.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Preset":
        data = data or {}
        return cls(
            id=str(data.get("id") or new_id()),
            name=str(data.get("name") or "Preset"),
            video_width=_int(data.get("video_width"), 0, 0, 100000),
            video_height=_int(data.get("video_height"), 0, 0, 100000),
            zones=[Zone.from_dict(z) for z in (data.get("zones") or [])],
            sign_style=(
                StyleSpec.from_dict(data["sign_style"])
                if isinstance(data.get("sign_style"), dict)
                else StyleSpec(name="Names", alignment=2)
            ),
        )

    def copy_with_new_id(self, name: str | None = None) -> "Preset":
        clone = Preset.from_dict(self.to_dict())
        clone.id = new_id()
        clone.name = name or f"{self.name} (copy)"
        for z in clone.zones:
            z.id = new_id()
        return clone

    def scaled_to(self, video_w: int, video_h: int) -> "Preset":
        """Scale zones to a different resolution."""
        if not (self.video_width and self.video_height and video_w and video_h):
            return self
        fx = video_w / self.video_width
        fy = video_h / self.video_height
        for z in self.zones:
            z.x = int(round(z.x * fx))
            z.y = int(round(z.y * fy))
            z.w = int(round(z.w * fx))
            z.h = int(round(z.h * fy))
        self.video_width, self.video_height = video_w, video_h
        return self


# ── Extraction result ────────────────────────────────────────────────────────
@dataclass
class ExtractedSub:
    """A grouped subtitle with the provenance needed by the UI.

    Preserve PaddleOCR and Lens readings so users can switch sources without
    repeating extraction. ``text`` is the active reading used for export.
    """

    zone_id: str
    zone_name: str
    style_name: str
    frame_start: int
    frame_end: int              # Last frame containing the text.
    text: str
    confidence: float           # Confidence from the best frame, 0..1.
    best_frame: int             # Source frame for Lens review.
    boxes: list = field(default_factory=list)  # Best-frame boxes in crop coordinates.
    source: str = "paddle"      # "paddle" | "lens" | "manual"
    edited: bool = False        # Edited manually in the table.
    paddle_text: str = ""       # Original PaddleOCR reading.
    lens_text: str = ""         # Google Lens reading (empty if not queried).
    # Reversible removal: discarded lines remain in the list for review/restoration.
    deleted: bool = False
    removed_by: str = ""        # Canonical removal reason.
    flagged: str = ""           # Reason for visual review.
    group_undo: dict | None = None   # Previous state of the survivor of a group.
    # Lens status: empty (not attempted), ok, failed, or pending.
    lens_status: str = ""
    lens_error: str = ""        # Last error for the table tooltip.

    event_kind: str = "dialogue"
    writing_mode: str = "horizontal"
    font_size: float = 0.0
    position: list = field(default_factory=list)
    track: list = field(default_factory=list)
    original: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)
    validation: dict = field(default_factory=dict)
    validation_status: str = "pending"
    onejev_text: str = ""
    gemini_text: str = ""       # Gemini proposal (empty if not queried).
    start_time: float | None = None
    end_time: float | None = None

    def __post_init__(self) -> None:
        if not self.paddle_text:
            self.paddle_text = self.text

    def restore_original(self) -> None:
        if self.original:
            if self.removed_by in (
                "no_visible_text",
                "visual_review",
                "language_review",
                "out_of_style",
                "scene_text",
                "sin_texto_visual",
                "revision_visual",
                "revision_idioma",
                "fuera_de_estilo",
                "texto_de_escena",
            ):
                self.validation["rejection_overridden"] = True
            self.apply_snapshot(self.original)
            self.start_time = self.original.get("start_time")
            self.end_time = self.original.get("end_time")
            self.deleted = self.original.get("deleted", False)
            self.removed_by = self.original.get("removed_by", "")
            self.validation_status = "review"

    # ── Lens status ──────────────────────────────────────────────────────────
    def needs_lens_retry(self) -> bool:
        """Whether Lens failed to respond and the line merits another attempt."""
        return self.lens_status in ("failed", "pending") and not self.deleted

    def mark_lens_ok(self) -> None:
        self.lens_status = "ok"
        self.lens_error = ""

    def mark_lens_failed(self, error: str = "", pending: bool = False) -> None:
        self.lens_status = "pending" if pending else "failed"
        self.lens_error = error

    # ── Discard and restore ──────────────────────────────────────────────────
    def discard(self, reason: str) -> None:
        self.deleted = True
        self.removed_by = reason

    def restore(self) -> None:
        if self.removed_by in (
            "no_visible_text",
            "visual_review",
            "language_review",
            "out_of_style",
            "scene_text",
            "sin_texto_visual",
            "revision_visual",
            "revision_idioma",
            "fuera_de_estilo",
            "texto_de_escena",
        ):
            self.validation["rejection_overridden"] = True
            self.validation_status = "review"
        self.deleted = False
        self.removed_by = ""

    def snapshot(self) -> dict:
        """State needed to undo a grouping."""
        return {
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "text": self.text,
            "source": self.source,
            "edited": self.edited,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "deleted": self.deleted,
            "removed_by": self.removed_by,
            "position": list(self.position),
            "track": [dict(p) for p in self.track],
            "event_kind": self.event_kind,
            "writing_mode": self.writing_mode,
            "font_size": self.font_size,
        }

    def apply_snapshot(self, data: dict) -> None:
        self.frame_start = int(data.get("frame_start", self.frame_start))
        self.frame_end = int(data.get("frame_end", self.frame_end))
        self.text = str(data.get("text", self.text))
        self.source = str(data.get("source", self.source))
        self.edited = bool(data.get("edited", self.edited))
        self.start_time = data.get("start_time", self.start_time)
        self.end_time = data.get("end_time", self.end_time)
        self.position = list(data.get("position", self.position))
        self.track = [dict(p) for p in data.get("track", self.track)]
        self.event_kind = data.get("event_kind", self.event_kind)
        self.writing_mode = data.get("writing_mode", self.writing_mode)
        self.font_size = float(data.get("font_size", self.font_size))

    # ── Reading selection ────────────────────────────────────────────────────
    def alternatives(self) -> dict[str, str]:
        """Available readings by source."""
        options = {"paddle": self.paddle_text}
        if self.onejev_text:
            options["onejev"] = self.onejev_text
        if self.gemini_text:
            options["gemini"] = self.gemini_text
        if self.lens_text:
            options["lens"] = self.lens_text
        if self.edited and self.text not in (
            self.paddle_text,
            self.lens_text,
            self.gemini_text,
        ):
            options["manual"] = self.text
        return options

    def has_choice(self) -> bool:
        """Whether there are two distinct readings to choose from."""
        return len(set(self.alternatives().values())) > 1

    def use_source(self, source: str) -> bool:
        """Change the active reading and return whether the text changed."""
        options = self.alternatives()
        if source not in options:
            return False
        new_text = options[source]
        changed = new_text != self.text
        self.text = new_text
        self.source = source
        if source != "manual":
            self.edited = False
        return changed

    def set_manual(self, text: str) -> None:
        self.text = text
        self.source = "manual"
        self.edited = True
        self.validation_status = "review"
        self.validation.pop("fingerprint", None)

    def other_source(self) -> str | None:
        """Return the alternate source, if any, for a table click."""
        if not self.has_choice():
            return None
        options = self.alternatives()
        order = [
            key
            for key in ("paddle", "onejev", "lens", "gemini", "manual")
            if key in options
        ]
        index = order.index(self.source) if self.source in order else -1
        return next(
            (
                order[(index + i) % len(order)]
                for i in range(1, len(order) + 1)
                if options[order[(index + i) % len(order)]] != self.text
            ),
            None,
        )

    def start_seconds(self, fps: float) -> float:
        return (
            self.start_time
            if self.start_time is not None
            else (self.frame_start / fps if fps else 0.0)
        )

    def end_seconds(self, fps: float) -> float:
        # videocr uses an exclusive end at index_end + 1; preserve that convention.
        return (
            self.end_time
            if self.end_time is not None
            else ((self.frame_end + 1) / fps if fps else 0.0)
        )

    # ── Session persistence ──────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "writing_mode": self.writing_mode,
            "font_size": self.font_size,
            "event_kind": self.event_kind,
            "position": self.position,
            "track": self.track,
            "original": self.original,
            "candidates": self.candidates,
            "validation": self.validation,
            "validation_status": self.validation_status,
            "onejev_text": self.onejev_text,
            "gemini_text": self.gemini_text,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
            "style_name": self.style_name,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "text": self.text,
            "confidence": self.confidence,
            "best_frame": self.best_frame,
            # Convert numpy OCR box coordinates to native floats for JSON.
            "boxes": [[[float(p[0]), float(p[1])] for p in box] for box in self.boxes],
            "source": self.source,
            "edited": self.edited,
            "paddle_text": self.paddle_text,
            "lens_text": self.lens_text,
            "deleted": self.deleted,
            "removed_by": self.removed_by,
            "flagged": self.flagged,
            "group_undo": self.group_undo,
            "lens_status": self.lens_status,
            "lens_error": self.lens_error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExtractedSub":
        from qiroocr.session import normalize_legacy

        data = normalize_legacy(data)
        sub = cls(
            zone_id=str(data.get("zone_id", "")),
            zone_name=str(data.get("zone_name", "")),
            style_name=str(data.get("style_name", "")),
            frame_start=int(data.get("frame_start", 0)),
            frame_end=int(data.get("frame_end", 0)),
            text=str(data.get("text", "")),
            confidence=float(data.get("confidence", 0.0)),
            best_frame=int(data.get("best_frame", 0)),
            boxes=data.get("boxes") or [],
        )
        for key in (
            "writing_mode",
            "font_size",
            "event_kind",
            "position",
            "track",
            "original",
            "candidates",
            "validation",
            "validation_status",
            "onejev_text",
            "gemini_text",
            "start_time",
            "end_time",
        ):
            if key in data:
                setattr(sub, key, data[key])
        sub.source = str(data.get("source", "paddle"))
        sub.edited = bool(data.get("edited", False))
        sub.paddle_text = str(data.get("paddle_text") or sub.text)
        sub.lens_text = str(data.get("lens_text", ""))
        sub.deleted = bool(data.get("deleted", False))
        sub.removed_by = str(data.get("removed_by", ""))
        sub.flagged = str(data.get("flagged", ""))
        sub.group_undo = data.get("group_undo")
        sub.lens_status = str(data.get("lens_status", ""))
        sub.lens_error = str(data.get("lens_error", ""))
        if sub.event_kind == "sign" and "writing_mode" not in data:
            from qiroocr.extraction.signs import infer_layout

            infer_layout(sub)
        return sub


@dataclass
class ZoneReport:
    """Per-zone summary for the final message."""

    zone_id: str
    zone_name: str
    subs: int = 0
    low_conf: int = 0
    lens_fixed: int = 0

    def to_dict(self) -> dict:
        return {
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
            "subs": self.subs,
            "low_conf": self.low_conf,
            "lens_fixed": self.lens_fixed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ZoneReport":
        return cls(
            zone_id=str(data.get("zone_id", "")),
            zone_name=str(data.get("zone_name", "")),
            subs=int(data.get("subs", 0)),
            low_conf=int(data.get("low_conf", 0)),
            lens_fixed=int(data.get("lens_fixed", 0)),
        )


# ── Sanitization helpers ─────────────────────────────────────────────────────
def _int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return default


def _float(value, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def _opt_int(value, lo: int, hi: int) -> int | None:
    if value is None or value == "":
        return None
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return None


def _num(value: float) -> str:
    """Format without unnecessary decimals: ``3.0`` -> ``'3'``, ``2.5`` -> ``'2.5'``."""
    return str(int(value)) if float(value).is_integer() else str(value)
