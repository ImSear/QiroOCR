"""Gemini video mode: uploads only the configured segment at low fps while OCR runs.

The uploaded proxy copy is lightweight (no audio, H.264, longest side ``video_max_side``)
and contains only frames from the extraction segments sampled at ``video_fps``. ``times``
records the original timestamp of each frame so Gemini timestamps on the proxy map back to
the source video even across gaps between disjoint ranges.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import threading
import time
from fractions import Fraction
from pathlib import Path

from qiroocr.gemini.client import GeminiClient, GeminiError
from qiroocr.i18n import tr, trf

MIME = "video/mp4"
UPLOAD_TTL_S = 46 * 3600            # File API uploads expire after 48 h.


def spans_for(zones, global_cfg) -> list[tuple[float, float | None]]:
    """Extraction time ranges in seconds: union of zone ranges or global window."""
    from qiroocr.models import parse_time
    raw = []
    for zone in zones or []:
        raw.extend(zone.effective_ranges(global_cfg))
    if not raw:
        raw = [(global_cfg.get("time_start") or "00:00:00", global_cfg.get("time_end") or "")]
    spans = sorted((parse_time(a or "0"), parse_time(b) if b else None) for a, b in raw)
    merged: list[list] = []
    for a, b in spans:
        if merged and (merged[-1][1] is None or a <= merged[-1][1] + 1.0):
            merged[-1][1] = None if merged[-1][1] is None or b is None else max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def parse_ranges(text: str) -> list[tuple[float, float | None]]:
    """Parse ``"00:00-02:30, 31:40-"`` -> ``[(0, 150), (1900, None)]``. Unparseable parts are skipped."""
    out = []
    for part in re.split(r"[,;\n]+", str(text or "")):
        if "-" not in part:
            continue
        a, b = (p.strip() for p in part.split("-", 1))
        start, end = parse_ts(a or "0"), (parse_ts(b) if b else None)
        if start is None or (b and end is None) or (end is not None and end <= start):
            continue
        out.append((start, end))
    return sorted(out, key=lambda r: r[0])


def sign_spans(zones, cfg) -> list[tuple[float, float | None]]:
    """Time ranges where Gemini searches for signs: extraction spans by default, full video
    (``sign_range = "all"``, e.g. to include endings), or ``sign_ranges``."""
    g = cfg.gemini
    mode = g.get("sign_range", "extraction")
    if mode == "all":
        return [(0.0, None)]
    if mode == "custom":
        custom = parse_ranges(g.get("sign_ranges", ""))
        if custom:
            return custom
    return spans_for(zones, cfg.globals)


def _key(video_path, spans, g) -> str:
    st = os.stat(video_path)
    raw = json.dumps([os.path.abspath(video_path), st.st_size, int(st.st_mtime), spans,
                      float(g.get("video_fps", 3.0)), int(g.get("video_max_side", 1280)), 2], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def make_proxy(video_path, spans, fps, max_side, out_path, status=None, is_cancelled=None) -> list[float]:
    """Write the lightweight proxy video and return the source timestamp (s) of each frame."""
    import av
    step = 1.0 / fps
    times: list[float] = []
    tmp = Path(str(out_path) + ".part")
    with av.open(str(video_path)) as src:
        stream = src.streams.video[0]
        stream.thread_type = "AUTO"
        w0, h0 = stream.codec_context.width, stream.codec_context.height
        scale = min(1.0, max_side / max(w0, h0))
        w, h = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2
        duration = float(stream.duration * stream.time_base) if stream.duration else \
            (src.duration / 1e6 if src.duration else 0.0)
        total = sum(((b if b is not None else duration) - a) for a, b in spans) or 1.0
        with av.open(str(tmp), "w", format="mp4") as out:
            rate = Fraction(fps).limit_denominator(100)
            tb = 1 / rate
            ostream = out.add_stream("libx264", rate=rate)
            ostream.codec_context.time_base = tb
            ostream.width, ostream.height, ostream.pix_fmt = w, h, "yuv420p"
            ostream.options = {"crf": "28", "preset": "veryfast", "g": str(max(1, int(fps * 10)))}
            done = 0.0
            for a, b in spans:
                src.seek(int(max(0.0, a - 2.0) / stream.time_base), stream=stream, backward=True)
                wanted = a
                for frame in src.decode(stream):
                    if is_cancelled is not None and is_cancelled():
                        raise GeminiError("cancelled", fatal=True)
                    t = frame.time
                    if t is None or t < wanted - 1e-6:
                        continue
                    if b is not None and t > b:
                        break
                    image = frame.reformat(width=w, height=h, format="yuv420p")
                    image.pts = len(times)
                    image.time_base = tb
                    for packet in ostream.encode(image):
                        out.mux(packet)
                    times.append(t)
                    while wanted <= t + 1e-6:     # First frame at or after each grid timestamp.
                        wanted += step
                    if status is not None and len(times) % 30 == 0:
                        status(trf("preparing the video {} %", min(99, int(100 * (done + t - a) / total))))
                done += ((b if b is not None else duration) - a)
            for packet in ostream.encode():
                out.mux(packet)
    os.replace(tmp, out_path)
    return times


class VideoJob:
    """Prepare and upload the video in the background from extraction start, then query
    Gemini for signs as soon as ready while OCR and validation continue."""

    def __init__(self, video_path, zones, cfg, is_cancelled=None):
        self.video_path = video_path
        self.g = dict(cfg.gemini)
        self.spans = sign_spans(zones, cfg)
        self.dialogue = [(z.y, z.h) for z in zones or [] if not str(z.id).startswith("__")]
        self._outer_cancelled = is_cancelled
        self._abandoned = False                  # Gemini phase timed out waiting; background thread must stop.
        self.max_wait_s = float(self.g.get("video_max_wait_s", 1800))
        self.status = tr("queued")
        self.result: dict | None = None
        self.error: BaseException | None = None
        self.uploaded_now = False
        self.client: GeminiClient | None = None
        self.events: list | None = None          # Signs already queried in the background.
        self.failed: list = []
        self.events_error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="gemini-video", daemon=True)
        self._thread.start()

    def is_cancelled(self) -> bool:
        return self._abandoned or bool(self._outer_cancelled and self._outer_cancelled())

    def _run(self):
        try:
            self.result = self._prepare()
        except BaseException as exc:  # noqa: BLE001 - Reported when reaching the Gemini phase.
            self.error = exc
            return
        if not self.g.get("add_signs", True) and not self.g.get("video_save_ass"):
            return
        try:
            from qiroocr.gemini.refine import query_video
            self.status = tr("Gemini is looking for signs")
            self.events, self.failed = query_video(self.result, self.client, self.g, self._zone_note(),
                                                   self._set, self.is_cancelled)
            self.status = trf("Gemini detected {} pieces of text", len(self.events))
        except BaseException as exc:  # noqa: BLE001 - Reported when reaching the Gemini phase.
            self.events_error = exc

    def _zone_note(self) -> str:
        try:
            import av
            with av.open(str(self.video_path)) as src:
                height = src.streams.video[0].codec_context.height or 1080
        except Exception:  # noqa: BLE001 - Only refines the prompt hint.
            height = 1080
        return "".join(f" (dialogue zone y={y * 1000 // height}-{(y + h) * 1000 // height})"
                       for y, h in self.dialogue[:2])

    def _prepare(self) -> dict:
        g = self.g
        client = self.client = GeminiClient(g, self.is_cancelled)
        fps = max(0.2, float(g.get("video_fps", 3.0)))
        key = _key(self.video_path, self.spans, g)
        folder = client.cache / "video"
        folder.mkdir(parents=True, exist_ok=True)
        meta_path, proxy = folder / f"{key}.json", folder / f"{key}.mp4"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                meta = {}
        if meta.get("file") and time.time() - meta.get("uploaded_at", 0) < UPLOAD_TTL_S:
            try:                                         # Recently uploaded: reuse existing File API object.
                self.status = tr("checking the previous upload")
                info = client.get_file(meta["file"]["name"])
                if info.get("state") in ("ACTIVE", "PROCESSING"):
                    meta["file"] = client.wait_active(info["name"]) if info["state"] != "ACTIVE" else info
                    self.status = tr("ready (uploaded earlier)")
                    return dict(meta, key=key, fps=fps)
            except GeminiError as exc:
                if str(exc) in ("cancelled", "canceled"):
                    raise
        if not meta.get("times") or not proxy.exists():
            self.status = tr("preparing the video")
            meta = {"times": make_proxy(self.video_path, self.spans, fps, int(g.get("video_max_side", 1280)),
                                        proxy, self._set, self.is_cancelled)}
        if not meta["times"]:
            raise GeminiError(tr("The selected range contains no frames"))
        size_mb = proxy.stat().st_size / 1e6
        self.status = trf("uploading the video ({} MB)", f"{size_mb:.0f}")
        info = client.upload_file(proxy, MIME, Path(self.video_path).stem[:100])
        self.status = tr("Gemini is processing the video")
        info = client.wait_active(info["name"])
        meta.update(file=info, uploaded_at=time.time(), size_mb=round(size_mb, 1))
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        self.uploaded_now = True
        self.status = tr("ready")
        return dict(meta, key=key, fps=fps)

    def _set(self, text):
        self.status = text

    def wait(self, progress=None, is_cancelled=None) -> dict:
        """Wait for upload and any background queries.

        Waits at most ``video_max_wait_s`` (30 min) before abandoning video mode so the
        phase can fall back to single frames instead of stalling indefinitely."""
        started = time.monotonic()
        while self._thread.is_alive():
            if is_cancelled is not None and is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                raise ExtractionCancelled()
            if self.max_wait_s > 0 and time.monotonic() - started > self.max_wait_s:
                self._abandoned = True
                raise GeminiError(trf(
                    "Gemini took over {} min with the video ({})",
                    f"{self.max_wait_s / 60:.0f}",
                    self.status,
                ))
            if progress is not None:
                progress("gemini", 0, 0, trf("Gemini: waiting for the video ({})…", self.status))
            self._thread.join(0.5)
        if self.error is not None:
            raise self.error
        return self.result


# ── Time mapping ─────────────────────────────────────────────────────────────────────────
def parse_ts(value) -> float | None:
    """Parse ``"MM:SS"``, ``"MM:SS.s"``, ``"H:MM:SS.s"``, or seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip().rstrip("s")
    if not text:
        return None
    if not re.fullmatch(r"[\d:.,]+", text):
        return None
    try:
        parts = [float(p.replace(",", ".")) for p in text.split(":")]
    except ValueError:
        return None
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def to_real(t_proxy: float, times: list[float], fps: float) -> float:
    """Map proxy timestamp to source video timestamp by interpolating between frames."""
    pos = max(0.0, t_proxy * fps)
    i = int(pos)
    if i >= len(times) - 1:
        return times[-1] + (pos - (len(times) - 1)) / fps
    a, b = times[i], times[i + 1]
    if b - a > 2.0 / fps:                     # Jump between disjoint segments: do not interpolate across the gap.
        return a + (pos - i) / fps
    return a + (b - a) * (pos - i)


def proxy_time(t_real: float, times: list[float], fps: float) -> float:
    return bisect.bisect_left(times, t_real) / fps


def write_ass(events, path, width=1920, height=1080) -> None:
    """Dump raw Gemini detections with Gemini timings for comparison (not final output)."""
    def ts(s):
        s = max(0.0, s)
        cs = int(round(s * 100))
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "",
             "[V4+ Styles]",
             "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
             "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
             "Alignment, MarginL, MarginR, MarginV, Encoding",
             "Style: Default,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,40,1",
             "Style: Names,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,40,1",
             "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for e in sorted(events, key=lambda e: e["start"]):
        style = "Names" if e["kind"] == "sign" else "Default"
        text = e["text"].replace("\n", "\\N") + ("\\N{\\fs40}" + e["description"] if e.get("description") else "")
        lines.append(f"Dialogue: 0,{ts(e['start'])},{ts(e['end'])},{style},,0,0,0,,{text}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
