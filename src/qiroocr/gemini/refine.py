"""Gemini phase: refine dialogue and sign text and add signs missed by OCR.

Timings never come from Gemini:
  - existing text: only ``text`` changes (and the Gemini reading is stored in ``gemini_text``);
  - new signs: Gemini gives text and location on a frame; start and end boundaries are
    tracked locally across frames until the region changes.
"""
from __future__ import annotations

from difflib import SequenceMatcher

import cv2
import numpy as np

from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.extraction.writer import chinese_part, has_chinese, one_line
from qiroocr.gemini.client import GeminiClient, GeminiError
from qiroocr.i18n import tr, trf

TEXT_PROMPT = (
    "You are an OCR proofreader for subtitles embedded in video. Each image is a subtitle crop preceded by its "
    "number and OCR reading. For each number return the EXACT text visible in the image: the same language and "
    "writing system (do not convert between traditional and simplified Chinese), without translating or adding or "
    "removing punctuation that is not visible. If the OCR reading is already correct, return it unchanged. Separate "
    "multiple lines with \\n. If the image has no legible text, return an empty string."
)
SIGN_PROMPT = (
    "Each image is a video frame preceded by its number. Find on-screen text that is NOT dialogue subtitles: signs, "
    "labels, titles, character or place names, on-screen notes, and text on objects (signs, screens, papers). Ignore "
    "dialogue subtitles (usually centered at the bottom{zones}), watermarks and fixed channel logos. For each text "
    "return the frame number, the exact text (without translation, in the same writing system; multiple lines "
    "separated by \\n), and its box_2d = [ymin, xmin, ymax, xmax] normalized from 0 to 1000. If there is none, return "
    "an empty list."
)
VIDEO_PROMPT = (
    "This video is a copy at {fps:g} frames per second of an episode with embedded subtitles. Analyze only the segment "
    "from {a} to {b} (file times). List EVERY text appearing on screen: dialogue subtitles{zones}, signs, labels, "
    "titles, character or place names, and on-screen notes. Every change in text is a new entry. For each entry "
    "return: start and end in MM:SS.ss format (absolute file time to hundredths: the first and last frame where the "
    "text is visible), exact text (same language and writing system, without translation; multiple lines separated by "
    "\\n), kind ('dialogue' for dialogue subtitles, 'sign' for everything else), and box_2d = [ymin, xmin, ymax, "
    "xmax] normalized from 0 to 1000. Ignore watermarks and fixed channel logos. If there is no text, return an empty "
    "list."
)
VIDEO_SIGNS_PROMPT = (
    "This video is a copy at {fps:g} frames per second of an episode with embedded subtitles. Analyze only the segment "
    "from {a} to {b} (file times) and extract only elements that are NOT dialogue: signs, signage and notices, titles "
    "and episode number, names of characters, places or factions (including labels on maps or people), descriptive "
    "cards, on-screen notes and questions, notices and text on objects (screens, papers). Do NOT list dialogue "
    "subtitles{zones}, watermarks or fixed channel logos. Include small or brief text too; if several appear at once, "
    "use one entry per item. For each entry return: start and end in MM:SS.ss format (absolute file time: the first "
    "and last visible frame); text: the main text as seen, only the Chinese part (omit English or other languages), "
    "without translation, in the same writing system and on one line (no line breaks); description: only if the sign "
    "also has explanatory text (e.g. a character card with a description), that additional Chinese text on one line; "
    "otherwise an empty string (never invent descriptions); kind = 'sign'; box_2d = [ymin, xmin, ymax, xmax] "
    "normalized from 0 to 1000. If a character is hard to read, use the context of the video's dialogue. If there is "
    "none, return an empty list."
)
VIDEO_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "start": {"type": "STRING"}, "end": {"type": "STRING"}, "text": {"type": "STRING"},
    "description": {"type": "STRING"},
    "kind": {"type": "STRING", "enum": ["dialogue", "sign"]},
    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}}}, "required": ["start", "end", "text", "kind"]}}
TEXT_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
SIGN_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "frame": {"type": "INTEGER"}, "text": {"type": "STRING"},
    "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}}}, "required": ["frame", "text", "box_2d"]}}


def _norm(text: str) -> str:
    return "".join(str(text or "").split())




def _jpeg(image, max_side: int, quality: int = 90) -> bytes:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _patch(frame, bounds):
    x0, y0, x1, y1 = map(int, bounds)
    crop = frame[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if crop.size == 0:
        return None
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def _same(a, b, threshold) -> bool:
    return a is not None and b is not None and float(np.abs(a - b).mean()) <= threshold


def run_gemini(video_path, zones, by_zone, cfg, progress=None, is_cancelled=None, video_job=None) -> tuple[int, str]:
    """Return (api_calls, ui_notice) without changing timings on existing lines.

    In video mode, ``video_job`` is the background upload started alongside extraction so
    signs are searched in the uploaded video rather than individual sampled frames."""
    import time
    phase_started = time.monotonic()
    g = cfg.gemini
    client = GeminiClient(g, is_cancelled)
    notes = []
    from qiroocr.extraction.timeline import AvCapture
    cap = AvCapture(video_path)
    if not cap.isOpened():
        return 0, tr("Gemini: could not open the video.")
    def step(label, fn):
        """Signs and text run independently so a transient failure on one does not stop the other."""
        try:
            return fn()
        except GeminiError as exc:
            if str(exc) in ("cancelled", "canceled"):
                raise ExtractionCancelled() from exc
            notes.append(trf("Gemini could not process {}: {}", label, exc))
            return None
    try:
        events = None
        if video_job is not None and (g.get("add_signs", True) or g.get("video_save_ass")):
            try:
                upload = video_job.wait(progress, is_cancelled)
                if video_job.events_error is not None:
                    raise video_job.events_error
                if video_job.events is not None:       # Already queried in the background during OCR.
                    events, failed = video_job.events, video_job.failed
                else:
                    events, failed = video_events(upload, cap, zones, cfg, client, progress, is_cancelled)
                if failed:
                    notes.append(trf("Gemini could not analyze {} video segment(s) ({}).", len(failed), failed[0]))
            except GeminiError as exc:
                if str(exc) in ("cancelled", "canceled"):
                    raise ExtractionCancelled() from exc
                if exc.fatal and exc.code == 429:          # Out of quota: stop further requests.
                    notes.append(str(exc))
                    _merge_stats(client, video_job)
                    return client.calls, " ".join(n for n in notes if n)
                notes.append(trf("Video mode unavailable ({}); using single frames.", exc))
            except ExtractionCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - Fall back to single frames if video mode fails.
                notes.append(trf("Video mode unavailable ({}); using single frames.", exc))
            _merge_stats(client, video_job)
        if events is not None and g.get("video_save_ass"):
            notes.append(_dump_ass(events, video_path, cfg, cap))
        if g.get("add_signs", True):
            if events is not None:
                notes.append(add_signs_video(events, cap, video_path, zones, by_zone, cfg, progress, is_cancelled))
            else:
                notes.append(step(tr("the signs"), lambda: add_signs(cap, video_path, zones, by_zone, cfg, client,
                                                                     progress, is_cancelled)))
        if g.get("fix_text", True):
            notes.append(step(tr("the text"), lambda: fix_texts(cap, zones, by_zone, cfg, client, progress, is_cancelled)))
    finally:
        cap.release()
    if client.switched:
        notes.insert(0, trf(
            "{} did not respond (overloaded or out of quota); {} was used.",
            g.get("model") or tr("The model"),
            client.switched,
        ))
    cached = trf(" ({} from cache)", client.cached) if client.cached else ""
    tokens = ", " + f"{client.tokens:,}".replace(",", ".") + " tokens" if client.tokens else ""
    minutes = (time.monotonic() - phase_started) / 60
    summary_tail = (
        trf("{} Gemini calls", client.calls) + f"{tokens}{cached}" + trf(" in {} min.", f"{minutes:.1f}")
        if client.calls or client.cached
        else ""
    )
    return client.calls, " ".join(n for n in notes if n) + (f" {summary_tail}" if summary_tail else "")


def _merge_stats(client, video_job) -> None:
    """Fold video-thread API calls and model fallbacks into the final summary notice."""
    other = getattr(video_job, "client", None)
    if other is None or other is client:
        return
    client.calls += other.calls
    client.tokens += other.tokens
    client.cached += other.cached
    if other.switched and not client.switched:
        client.switched = client.model = other.switched
    video_job.client = client                  # Avoid counting twice.


def _cancel(is_cancelled):
    if is_cancelled is not None and is_cancelled():
        raise ExtractionCancelled()


# ── Text correction ──────────────────────────────────────────────────────────
_T2S = []


def _variant_only(a: str, b: str) -> bool:
    """Return True when only traditional vs. simplified Chinese characters differ."""
    if not _T2S:
        try:
            import opencc
            _T2S.append(opencc.OpenCC("t2s").convert)
        except Exception:  # noqa: BLE001 - Cannot check variants without OpenCC.
            _T2S.append(None)
    convert = _T2S[0]
    return bool(convert) and convert(_norm(a)) == convert(_norm(b))


def decide(sub, proposal: str, mode: str = "safe", min_similarity: float = 0.5) -> str:
    """Return ``same``, ``applied``, ``proposed`` (saved for review), or ``ignored``.

    In safe mode, changes are only applied when corroborated by another local reading
    (PaddleOCR, Lens, OneJev, or another candidate frame); otherwise the proposal is
    flagged for user review and the existing line text stays intact."""
    new = str(proposal or "").strip()
    if not _norm(new):
        return "ignored"                 # Never discard a line just because Gemini returned empty text.
    if _norm(new) == _norm(sub.text):
        sub.gemini_text = sub.text
        return "same"
    if _variant_only(new, sub.text):
        return "ignored"                 # Preserve the writing system visible in the video.
    sub.gemini_text = new
    similar = SequenceMatcher(None, _norm(new), _norm(sub.text)).ratio() >= min_similarity
    readings = {_norm(t) for t in (sub.paddle_text, sub.lens_text, sub.onejev_text) if t}
    frames = {_norm(c.get("text", "")) for c in sub.candidates if isinstance(c, dict)}
    agrees = _norm(new) in readings or (similar and _norm(new) in frames)
    if agrees or (mode == "apply_all" and similar):
        sub.use_source("gemini")
        return "applied"
    sub.flagged = f"Gemini proposes: {new}"
    return "proposed"


def fix_texts(cap, zones, by_zone, cfg, client, progress, is_cancelled) -> str:
    from qiroocr.lens.crops import crop_for
    from qiroocr.validation.runner import fingerprint
    g = cfg.gemini
    zone_by_id = {z.id: z for z in zones}
    subs = sorted((s for rows in by_zone.values() for s in rows
                   if not s.deleted and not s.edited and s.zone_id in zone_by_id and _norm(s.text)),
                  key=lambda s: s.best_frame)
    batch = max(1, int(g.get("batch", 12)))
    crop_cfg = {"tight_crop": True, "crop_padding": 16, "min_height": 64}
    counts = {"same": 0, "applied": 0, "proposed": 0, "ignored": 0}
    total = len(subs)
    chunks = []                     # Read crops sequentially; video access is not thread-safe.
    for start in range(0, total, batch):
        _cancel(is_cancelled)
        images, by_id = [], {}
        for i, sub in enumerate(subs[start:start + batch], start=1):
            crop = crop_for(cap, sub, zone_by_id[sub.zone_id], crop_cfg)
            if crop is None:
                continue
            by_id[i] = sub
            images.append((f"[{i}] OCR: {sub.text}", _jpeg(crop, 1024)))
        if images:
            chunks.append((images, by_id))
        if progress is not None and len(chunks) % 5 == 0:
            progress("gemini", min(total, start + batch), total, tr("Text: preparing crops"))
    # Run requests concurrently so 503/quota backoffs do not accumulate serially.
    # Completed batches are collected in completion order with a global timeout and Stop support.
    import time
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    workers = max(1, min(int(g.get("text_workers", 3)), len(chunks) or 1))
    limit = float(g.get("text_max_s", 900))
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {pool.submit(client.generate, TEXT_PROMPT, images, TEXT_SCHEMA): by_id for images, by_id in chunks}
    finished_n, failed, timed_out = 0, [], False
    try:
        while pending:
            _cancel(is_cancelled)
            if limit > 0 and time.monotonic() - started > limit:
                timed_out = True
                client.abort = True                 # In-flight worker requests will abort.
                break
            done, _ = wait(list(pending), timeout=0.5, return_when=FIRST_COMPLETED)
            for future in done:
                by_id = pending.pop(future)
                finished_n += 1
                try:
                    answer = future.result()
                except GeminiError as exc:
                    if str(exc) in ("cancelled", "canceled"):
                        raise ExtractionCancelled() from exc
                    if exc.fatal:
                        raise
                    failed.append(str(exc))        # One failed batch does not stop the others.
                    continue
                for item in answer if isinstance(answer, list) else []:
                    sub = by_id.get(item.get("id")) if isinstance(item, dict) else None
                    if sub is None:
                        continue
                    result = decide(sub, item.get("text", ""), g.get("mode", "safe"), float(g.get("min_similarity", 0.5)))
                    counts[result] += 1
                    if result == "applied":
                        sub.validation["fingerprint"] = fingerprint(sub, cfg.validation)
            if progress is not None and done:
                progress(
                    "gemini",
                    min(total, finished_n * batch),
                    total,
                    trf("Text: {} corrected ({}/{} batches)", counts["applied"], finished_n, len(chunks)),
                )
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)     # Do not block on stalled threads.
    if counts["proposed"]:
        out = trf(
            "Gemini reviewed {} lines: {} corrected, {} suggestions to review.",
            total,
            counts["applied"],
            counts["proposed"],
        )
    else:
        out = trf("Gemini reviewed {} lines: {} corrected.", total, counts["applied"])
    if timed_out:
        out += " " + trf(
            "Stopped after {} min: {} of {} batches were left unreviewed (they can be repeated; answered batches stay cached).",
            f"{limit / 60:.0f}",
            len(pending),
            len(chunks),
        )
    if failed:
        out += " " + trf("{} batch(es) got no answer ({}).", len(failed), failed[0])
    return out

# ── Signs ────────────────────────────────────────────────────────────────────
def _read(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def extent(cap, index, bounds, fps, num_frames, max_s=20.0, threshold=10.0) -> tuple[int, int]:
    """First and last frame where ``bounds`` remains visually similar to ``index``.
    Reads sequentially from before the target frame with a single seek per sign."""
    limit = int(max_s * fps)
    first = max(0, index - limit)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    patches = []
    for n in range(first, min(num_frames, index + limit + 1)):
        ok, frame = cap.read()
        if not ok:
            break
        patches.append(_patch(frame, bounds))
        if n > index and not _same(patches[-1], patches[index - first], threshold):
            # Two consecutive different frames end the sign; a single outlier does not cut it.
            if len(patches) >= 2 and not _same(patches[-2], patches[index - first], threshold):
                break
    if index - first >= len(patches):
        return index, index
    ref = patches[index - first]
    start = index
    while start - 1 >= first and _same(patches[start - 1 - first], ref, threshold):
        start -= 1
    end = index
    while end + 1 - first < len(patches) and _same(patches[end + 1 - first], ref, threshold):
        end += 1
    return start, end


def _hms(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{seconds % 60:06.3f}"


def ocr_extents(video_path, found, cfg, fps, size, progress=None, is_cancelled=None) -> list:
    """Measure each sign's start and end frames using local OCR.

    ``found``: [(frame, bounds, text[, (t0, t1)])]. Creates a temporary zone around each
    box within ±sign_max_s (or ±2 s around Gemini's video-mode window) and follows
    matching OCR readings across the seed frame to cover fades and letter-by-letter reveals.
    Returns [(start_frame, end_frame, frame_boxes, text, conf) or None] in order."""
    from qiroocr.extraction.pipeline import extract
    from qiroocr.extraction.postprocess import merge_similar
    from qiroocr.models import StyleSpec, Zone
    if not found:
        return []
    g = cfg.gemini
    width, height = size
    max_s = float(g.get("sign_max_s", 20.0))
    zones = []
    for i, (index, bounds, text, *window) in enumerate(found):
        x0, y0, x1, y1 = bounds
        mx, my = (x1 - x0) * 0.15 + 8, (y1 - y0) * 0.3 + 8
        x, y = int(max(0, x0 - mx)), int(max(0, y0 - my))
        w, h = int(min(width, x1 + mx)) - x, int(min(height, y1 + my)) - y
        t = index / fps
        # ±2 s: wider margins can merge nearby similar signs into the chain.
        t0, t1 = (window[0][0] - 2.0, window[0][1] + 2.0) if window else (t - max_s, t + max_s)
        zones.append(Zone(id=f"gemini_sign_{i}", name=f"Sign {i + 1}", x=x, y=y, w=w, h=h,
                          use_global_time=False, time_start=_hms(t0), time_end=_hms(t1),
                          style=StyleSpec(name="Signs")))
    settings = dict(cfg.globals, signs=dict(cfg.signs, enabled=False))
    # Over animated backgrounds, sampling every other frame halves OCR cost while keeping
    # boundaries within roughly ±1 frame.
    settings["frames_to_skip"] = max(0, int(g.get("sign_frames_to_skip", 1)))
    settings.pop("time_start", None)
    settings.pop("time_end", None)
    def tick(phase, done, total, msg=""):
        if progress is not None:
            progress("gemini", done, total, trf("Signs: measuring timing with OCR {}", msg).strip())
    _, by_zone = extract(video_path, zones, settings, tick, is_cancelled)
    out = []
    gap = max(2, round(0.3 * fps))
    for zone, (index, _, text, *_) in zip(zones, found):
        rows = sorted(merge_similar(by_zone.get(zone.id, []), 0.8, max_gap_frames=gap), key=lambda s: s.frame_start)
        want = _norm(text).replace("\n", "")
        def like(sub):
            got = _norm(sub.text).replace("\n", "")
            if not got:
                return False
            common = sum(min(got.count(c), want.count(c)) for c in set(got))   # Independent of line order.
            return SequenceMatcher(None, got, want).ratio() >= 0.5 or got in want or want in got or \
                common / max(len(got), len(want)) >= 0.6
        hits = [s for s in rows if like(s)]
        seed = next((s for s in hits if s.frame_start - gap <= index <= s.frame_end + gap), None)
        if seed is None:
            out.append(None)
            continue
        start, end = seed.frame_start, seed.frame_end
        changed = True
        while changed:                      # Extend chain of similar readings adjacent to the seed.
            changed = False
            for s in hits:
                if s.frame_end >= start - gap and s.frame_start < start:
                    start, changed = s.frame_start, True
                if s.frame_start <= end + gap and s.frame_end > end:
                    end, changed = s.frame_end, True
        boxes = [[[float(p[0]) + zone.x, float(p[1]) + zone.y] for p in box] for box in seed.boxes]
        out.append((start, end, boxes, seed.text, float(seed.confidence or 0.0)))
    return out


def add_signs(cap, video_path, zones, by_zone, cfg, client, progress, is_cancelled) -> str:
    from qiroocr.extraction.signs import SIGN_ZONE, infer_layout, overlap, rect
    from qiroocr.models import ExtractedSub
    g = cfg.gemini
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first = _read(cap, 0)
    if first is None or not num_frames:
        return tr("Gemini: could not read the video to look for signs.")
    height, width = first.shape[:2]
    dialogue = [z.clamped(width, height) for z in zones if z.id != SIGN_ZONE]
    dialogue = [(x, y, x + w, y + h) for x, y, w, h in dialogue]
    zone_note = "".join(f"; dialogue zone y={y0 * 1000 // height}-{y1 * 1000 // height}" for _, y0, _, y1 in dialogue[:3])
    prompt = SIGN_PROMPT.format(zones=zone_note)
    step = max(1, int(float(g.get("sign_interval_s", 2.0)) * fps))
    batch = max(1, int(g.get("sign_batch", 6)))
    threshold = float(g.get("sign_threshold", 10.0))
    signs = by_zone.setdefault(SIGN_ZONE, [])
    existing = [s for rows in by_zone.values() for s in rows if not s.deleted]
    spans = _sign_frames(zones, cfg, fps, num_frames)   # Search only within configured sign spans.
    frames = sorted({i for a, b in (spans or [(0, num_frames - 1)]) for i in range(a, b + 1, step)})
    samples, last = [], None
    for index in frames:                            # Skip nearly identical samples.
        _cancel(is_cancelled)
        frame = _read(cap, index)
        if frame is None:
            continue
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32)
        if float(small.mean()) < 12 or (last is not None and float(np.abs(small - last).mean()) < 3):
            continue
        last = small
        samples.append((index, _jpeg(frame, int(g.get("sign_max_side", 1280)), 85)))
        if progress is not None and len(samples) % 20 == 0:
            progress("gemini", index, num_frames, trf("Signs: {} frames chosen", len(samples)))
    found = []                                      # Signs seen by Gemini that OCR missed.
    for start in range(0, len(samples), batch):
        _cancel(is_cancelled)
        chunk = samples[start:start + batch]
        answer = client.generate(prompt, [(f"[{i}]", jpeg) for i, (_, jpeg) in enumerate(chunk, start=1)], SIGN_SCHEMA)
        for item in answer if isinstance(answer, list) else []:
            try:
                index = chunk[int(item["frame"]) - 1][0]
                y0, x0, y1, x1 = (float(v) for v in item["box_2d"][:4])
                text = one_line(item["text"])
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if not _norm(text) or not 0 <= x0 < x1 <= 1000 or not 0 <= y0 < y1 <= 1000:
                continue
            pad = 0.01
            bounds = (max(0, (x0 / 1000 - pad) * width), max(0, (y0 / 1000 - pad) * height),
                      min(width, (x1 / 1000 + pad) * width), min(height, (y1 / 1000 + pad) * height))
            cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
            if any(a <= cx <= c and b <= cy <= d for a, b, c, d in dialogue):
                continue                             # Dialogue zones are already covered by OCR.
            if g.get("chinese_only", True):
                if not has_chinese(text):
                    continue
                text = chinese_part(text)
            if _known(existing, index, bounds, text, step, rect, overlap):
                continue
            window = float(g.get("sign_max_s", 20.0)) * fps
            if any(abs(index - f) <= window and overlap(b, bounds) > 0.3 and
                   SequenceMatcher(None, _norm(t), _norm(text)).ratio() > 0.6 for f, b, t in found):
                continue                             # Same sign seen in another sample.
            found.append((index, bounds, text))
        if progress is not None:
            progress("gemini", min(len(samples), start + batch), len(samples), trf("Signs: {} found", len(found)))
    return _finish_signs(found, cap, video_path, cfg, fps, num_frames, (width, height), spans, signs,
                         progress, is_cancelled)


def _sign_frames(zones, cfg, fps, num_frames) -> list[tuple[int, int]]:
    """Frame spans where Gemini searches for signs; see ``video.sign_spans``."""
    from qiroocr.gemini.video import sign_spans
    out = []
    for a, b in sign_spans(zones, cfg):
        first_f = int(a * fps)
        last_f = int(b * fps) if b is not None else num_frames - 1
        out.append((max(0, first_f), min(num_frames - 1, last_f)))
    return [s for s in out if s[0] <= s[1]] or [(0, max(0, num_frames - 1))]


def _finish_signs(found, cap, video_path, cfg, fps, num_frames, size, spans, signs, progress, is_cancelled) -> str:
    """Measure discovered sign timings with local OCR and add them to the signs zone.
    Falls back to Gemini's video-mode timing or local visual stability when OCR cannot read them."""
    from qiroocr.extraction.signs import SIGN_ZONE, infer_layout, rect
    from qiroocr.models import ExtractedSub
    g = cfg.gemini
    threshold = float(g.get("sign_threshold", 10.0))
    try:
        measured = ocr_extents(video_path, found, cfg, fps, size, progress, is_cancelled)
    except ExtractionCancelled:
        raise
    except Exception:  # noqa: BLE001 - Fall back to image stability if OCR fails.
        measured = [None] * len(found)
    added = approx = 0
    for (index, bounds, gemini, *extra), result in zip(found, measured):
        window = extra[:1]                      # Gemini's (t0, t1) in video mode.
        described = len(extra) > 1 and bool(extra[1])   # "title\ndescription"
        box = [[bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]]]
        text, ocr_text, source = gemini, "", "gemini"
        if result:
            first_f, last_f, boxes, ocr_text, _ = result
            boxes = boxes or [box]
            note = "Sign added by Gemini (OCR timing)"
            # Keep Gemini's text because OCR in that box can pick up fragments of
            # neighboring signs; OCR text remains available as an editor alternative.
        elif window:
            first_f, last_f = int(round(window[0][0] * fps)), int(round(window[0][1] * fps))
            boxes = [box]
            note = "Sign added by Gemini; Gemini timing (OCR could not read it): review"
            approx += 1
        else:
            first_f, last_f = extent(cap, index, bounds, fps, num_frames, float(g.get("sign_max_s", 20.0)), threshold)
            boxes = [box]
            note = "Sign added by Gemini; approximate timing (OCR could not read it): review"
            approx += 1
        span = next(((a, b) for a, b in spans if a <= index <= b), None)
        if span:
            first_f, last_f = max(first_f, span[0]), min(last_f, span[1])
        x0, y0, _, _ = rect([p for b in boxes for p in b])
        sub = ExtractedSub(SIGN_ZONE, "Automatic signs", "Signs", first_f, last_f, text, 0.9, index,
                           boxes=boxes, event_kind="sign", position=[x0, y0], source=source,
                           candidates=[{"text": text, "frame": index, "confidence": 0.9}])
        sub.paddle_text = ocr_text or text
        sub.gemini_text = gemini
        if described:
            sub.validation["sign_desc"] = True  # Written in .ass as "title\N{\fs40}description".
        sub.validation_status = "review"
        sub.flagged = note
        infer_layout(sub, boxes)
        signs.append(sub)
        added += 1
    signs.sort(key=lambda s: s.frame_start)
    if approx:
        return trf("Gemini added {} signs", added) + trf(" ({} with approximate timing).", approx)
    return trf("Gemini added {} signs.", added)


# ── Video mode ───────────────────────────────────────────────────────────────
def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def query_video(upload, client, g, zone_note="", status=None, is_cancelled=None) -> tuple[list[dict], list[str]]:
    """Return all text Gemini sees in the uploaded video (mapped to source timestamps)
    and any failed segments.

    Queries segments of ``video_segment_s`` in parallel (``video_workers`` at a time);
    if one segment fails, the remaining segments continue. Called in the background by
    ``VideoJob`` right after upload while OCR and validation proceed."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from qiroocr.gemini.video import MIME, parse_ts, to_real
    times, fps = upload["times"], float(upload["fps"])
    info = upload["file"]
    duration = len(times) / fps
    seg = max(30.0, float(g.get("video_segment_s", 300.0)))
    overlap = 4.0
    starts = [k * seg for k in range(int(duration // seg) + (1 if duration % seg > 1 else 0))] or [0.0]
    # Including dialogues makes Gemini focus on dialogue and skip smaller signs.
    template = VIDEO_PROMPT if g.get("video_dialogues") else VIDEO_SIGNS_PROMPT
    stop: list[GeminiError] = []          # Fatal error (out of quota, bad key): stop issuing new calls.
    lock = threading.Lock()

    def ask(a):
        if stop:
            return None, stop[0]
        if is_cancelled is not None and is_cancelled():
            raise GeminiError("cancelled", fatal=True)
        end = min(duration, a + seg + overlap)
        prompt = template.format(fps=fps, a=_mmss(a), b=_mmss(end), zones=zone_note)
        try:
            return client.generate_video(prompt, info["uri"], info.get("mimeType") or MIME, upload["key"],
                                         VIDEO_SCHEMA, a, end, fps), None
        except GeminiError as exc:
            if str(exc) in ("cancelled", "canceled"):
                raise
            if exc.fatal:
                with lock:
                    stop.append(exc)
            return None, exc

    results: dict[int, tuple] = {}
    workers = max(1, min(int(g.get("video_workers", 3)), len(starts)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(ask, a): n for n, a in enumerate(starts)}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                if status is not None:
                    status(trf("Gemini is analyzing the video: {}/{} segments", len(results), len(starts)))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    events, failed = [], []
    for n, a in enumerate(starts):
        answer, exc = results.get(n, (None, GeminiError(tr("no response"))))
        b = min(duration, a + seg)
        if exc is not None:
            failed.append((a, exc))
            continue
        items = []
        for item in answer if isinstance(answer, list) else []:
            try:
                t0, t1 = parse_ts(item.get("start")), parse_ts(item.get("end"))
                text = one_line(item.get("text") or "")
                description = one_line(item.get("description") or "")
            except AttributeError:
                continue
            if t0 is None or not _norm(text):
                continue
            items.append((t0, t1 if t1 is not None and t1 >= t0 else t0 + 1.0 / fps, text, description, item))
        if a > 0 and items and max(t0 for t0, *_ in items) < a - 2.0:
            items = [(t0 + a, t1 + a, *rest) for t0, t1, *rest in items]    # Convert segment-relative times.
        for t0, t1, text, description, item in items:
            if not a - 1.0 <= t0 < (b if n < len(starts) - 1 else b + overlap):
                continue                       # Items starting in the overlap belong to the next segment.
            box = item.get("box_2d") if isinstance(item.get("box_2d"), list) else None
            events.append({"start": to_real(t0, times, fps), "end": to_real(t1 + 1.0 / fps, times, fps),
                           "text": text, "description": description if description != text else "",
                           "kind": item.get("kind") or "dialogue", "box": box})
    if failed:
        fatal = next((exc for _, exc in failed if exc.fatal), None)
        # Keep partial results when quota runs out mid-video; raise other fatal errors.
        if fatal is not None and not (fatal.code == 429 and events):
            raise fatal
        if len(failed) == len(starts):
            raise failed[-1][1]
    events.sort(key=lambda e: e["start"])
    kept = []                                  # Deduplicate overlapping readings across adjacent segments.
    for e in events:
        if not any(k["text"] == e["text"] and abs(k["start"] - e["start"]) < 2.0 for k in kept[-20:]):
            kept.append(e)
    events = kept
    return events, [f"{_mmss(to_real(a, times, fps))}: {exc}" for a, exc in failed]


def video_events(upload, cap, zones, cfg, client, progress, is_cancelled) -> tuple[list[dict], list[str]]:
    """Fallback to run ``query_video`` synchronously when background querying did not run."""
    from qiroocr.extraction.signs import SIGN_ZONE
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    zone_note = "".join(f" (dialogue zone y={z.y * 1000 // height}-{(z.y + z.h) * 1000 // height})"
                        for z in zones[:2] if z.id != SIGN_ZONE)
    status = (lambda msg: progress("gemini", 0, 0, msg)) if progress is not None else None
    events, failed = query_video(upload, client, cfg.gemini, zone_note, status, is_cancelled)
    if progress is not None:
        progress("gemini", 1, 1, trf("Gemini detected {} pieces of text in the video", len(events)))
    return events, failed


def add_signs_video(events, cap, video_path, zones, by_zone, cfg, progress, is_cancelled) -> str:
    """Add signs Gemini saw in the video that OCR missed, measuring timings with local OCR
    inside Gemini's window (falling back to Gemini's times only if OCR cannot read them)."""
    from qiroocr.extraction.signs import SIGN_ZONE, overlap, rect
    g = cfg.gemini
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    dialogue = [z.clamped(width, height) for z in zones if z.id != SIGN_ZONE]
    dialogue = [(x, y, x + w, y + h) for x, y, w, h in dialogue]
    spans = _sign_frames(zones, cfg, fps, num_frames)
    signs = by_zone.setdefault(SIGN_ZONE, [])
    existing = [s for rows in by_zone.values() for s in rows if not s.deleted]
    step = max(1, int(fps))
    found = []
    for e in events:
        box = e.get("box")
        if e["kind"] != "sign" or not box or len(box) < 4:
            continue
        try:
            y0, x0, y1, x1 = (float(v) for v in box[:4])
        except (TypeError, ValueError):
            continue
        if not 0 <= x0 < x1 <= 1000 or not 0 <= y0 < y1 <= 1000:
            continue
        pad = 0.01
        bounds = (max(0, (x0 / 1000 - pad) * width), max(0, (y0 / 1000 - pad) * height),
                  min(width, (x1 / 1000 + pad) * width), min(height, (y1 / 1000 + pad) * height))
        cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in dialogue):
            continue
        index = int((e["start"] + e["end"]) / 2 * fps)
        if not any(a <= index <= b for a, b in spans):
            continue
        description = e.get("description") or ""
        text = e["text"] + ("\n" + description if description else "")
        if g.get("chinese_only", True):
            if not has_chinese(text):
                continue                        # Skip logos and non-Chinese text.
            text = chinese_part(text)
        if _known(existing, index, bounds, e["text"], step, rect, overlap):
            continue
        if any(abs(index - f) <= (e["end"] - e["start"]) * fps + step and overlap(bo, bounds) > 0.3 and
               SequenceMatcher(None, _norm(t), _norm(text)).ratio() > 0.6 for f, bo, t, *_ in found):
            continue
        found.append((index, bounds, text, (e["start"], e["end"]), bool(description)))
    return _finish_signs(found, cap, video_path, cfg, fps, num_frames, (width, height), spans, signs,
                         progress, is_cancelled)


def _dump_ass(events, video_path, cfg, cap) -> str:
    from qiroocr.extraction.writer import resolve_output_base
    from qiroocr.gemini.video import write_ass
    base = resolve_output_base(video_path, cfg.output)
    path = base.with_name(base.name + ".gemini.ass")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ass(events, path, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920),
                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080))
    except OSError as exc:
        return trf("Could not save {}: {}.", path.name, exc)
    return trf("Gemini timing saved in {}.", path.name)


def _known(existing, index, bounds, text, step, rect, overlap) -> bool:
    """Return True if a line with matching text already exists near this box and frame."""
    for sub in existing:
        if not sub.frame_start - step <= index <= sub.frame_end + step:
            continue
        similar = SequenceMatcher(None, _norm(sub.text), _norm(text)).ratio() > 0.6 or \
            (_norm(text) and (_norm(text) in _norm(sub.text) or _norm(sub.text) in _norm(text)))
        if sub.event_kind == "sign" and sub.boxes:
            box = rect([p for b in sub.boxes for p in b])      # Sign zone spans the full frame.
            if overlap(box, bounds) > 0.2 or similar:
                return True
        elif similar:
            return True
    return False
