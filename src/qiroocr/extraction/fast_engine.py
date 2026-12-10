"""Fast engine (QiroJudge/OneJev + Google Lens) inside the main application.

Uses the same preset zones with their time ranges, styles, and language, the results
table, session saving, and export as the classic engine. Only how lines are obtained
changes: instead of PaddleOCR + validation, it runs the ``qiroocr_fast`` pipeline
(mask segmentation, Lens as reader, and the decider only for joins and text changes).
"""
from __future__ import annotations

from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.models import ExtractedSub, Preset, Zone, parse_time

# Map application language codes to Google Lens codes.
_LENS_LANG = {"ch": "zh", "chinese_cht": "zh", "en": "en", "japan": "ja", "korean": "ko",
              "ru": "ru", "fr": "fr", "german": "de", "es": "es"}


def ocr_language(zone: Zone, cfg) -> str:
    from qiroocr.extraction.onnx_ocr import normalize_lang
    return normalize_lang(zone.effective("lang", cfg.globals) or "ch")


def lens_language(zone: Zone, cfg) -> str:
    return _LENS_LANG.get(ocr_language(zone, cfg), "zh")


def zone_ranges(zone: Zone, cfg) -> list[tuple[float, float | None]]:
    """Zone time segments (start, end) in seconds; None end = until end of video."""
    out = []
    for a, b in zone.effective_ranges(cfg.globals):
        t0 = parse_time(a) if a else 0.0
        t1 = parse_time(b) if b else None
        out.append((t0, t1 or None))
    return out


def extract_fast(video_path: str, info, zones: list[Zone], cfg, progress=None, is_cancelled=None) -> dict:
    """Return ``{zone.id: [ExtractedSub]}`` in the same shape as the classic engine."""
    from qiroocr_fast.pipeline import Options, run

    g = cfg.globals
    by_zone: dict[str, list[ExtractedSub]] = {}
    n_tasks = sum(len(zone_ranges(z, cfg)) for z in zones)
    task = 0

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    for zone in zones:
        x, y, w, h = zone.clamped(info.width, info.height)
        if w < 8 or h < 8:
            by_zone[zone.id] = []
            continue
        subs: list[ExtractedSub] = []
        for t0, t1 in zone_ranges(zone, cfg):
            if cancelled():
                raise ExtractionCancelled()
            task += 1
            tag = f"{zone.name}" + (f" ({task}/{n_tasks})" if n_tasks > 1 else "")

            def prog(phase, done, total, msg="", _tag=tag):
                if progress:
                    progress(phase, done, total, f"{_tag}  {msg}".strip())

            dec = _decider(cfg)
            ocr_lang = ocr_language(zone, cfg)
            cjk_lang = ocr_lang in ("ch", "chinese_cht", "japan")
            opt = Options(video_path, (x, y, w, h), t0, t1, write_files=False,
                          lens_lang=lens_language(zone, cfg), lens_workers=int(g.get("fast_lens_workers", 8)),
                          split_changes=bool(g.get("fast_split_changes", True)),
                          flow="qiro_hybrid" if dec == "qirojudge" else "lens_first",
                          lens_mode=str(g.get("fast_lens_mode") or "selective"),
                          device=str(g.get("device") or "auto"),
                          refine_mode="mask",
                          ocr_lang=ocr_lang,
                          require_cjk=cjk_lang,
                          simplified=lens_language(zone, cfg) == "zh" and g.get("lang", "ch") != "chinese_cht",
                          use_cache=bool(cfg.lens.get("cache_enabled", True)),
                          decider=dec)
            try:
                report = run(opt, log=None, is_cancelled=is_cancelled, progress=prog)
            except KeyboardInterrupt:
                raise ExtractionCancelled() from None
            subs += _to_subs(report["lines"], zone, info)
        subs.sort(key=lambda s: (s.frame_start, s.frame_end))
        by_zone[zone.id] = subs
    return by_zone


def _decider(cfg) -> str:
    """Settings decision model -> fast engine name (QiroJudge, OneJev, or Gemini)."""
    from qiroocr_fast.pipeline import DECIDERS
    v = cfg.validation
    backend = str(v.get("backend") or "qirojudge").lower()
    if backend in ("qirojudge", "gemini"):
        return backend
    name = f"{backend}-{v.get('model') or '0.8b'}"
    return name if name in DECIDERS else "onejev-q8"


def _frame_of(seconds: float, info) -> int:
    tl = getattr(info, "timeline", None)
    if tl is not None and len(tl.times):
        idx = int(tl.index(seconds))
        if idx >= len(tl.times):
            if abs(getattr(tl, "final", tl.times[-1]) - seconds) < abs(tl.times[-1] - seconds):
                return len(tl.times)
            return len(tl.times) - 1 if seconds <= tl.times[-1] + 1e-4 else len(tl.times)
        if idx > 0 and abs(tl.times[idx - 1] - seconds) < abs(tl.times[idx] - seconds):
            return idx - 1
        return idx
    return int(round(seconds * (info.fps or 25.0)))


def _to_subs(rows: list[dict], zone: Zone, info) -> list[ExtractedSub]:
    out = []
    for r in rows:
        first = _frame_of(r["t_start"], info)
        last = max(first, _frame_of(r["t_end"], info) - 1)
        text = r["text"].strip()
        if not text:
            continue
        sub = ExtractedSub(
            zone_id=zone.id, zone_name=zone.name, style_name=zone.style.ass_name(),
            frame_start=first, frame_end=last, text=text, confidence=0.99,
            best_frame=(first + last) // 2, source="lens", lens_text=text, lens_status="ok",
            validation_status="confirmed")
        sub.paddle_text = ""          # this engine does not use PaddleOCR
        sub.start_time, sub.end_time = r["t_start"], r["t_end"]
        flags = [n for n in r.get("notes", []) if n.startswith(("absorbed", "split_change", "credits_filtered", "unstable"))]
        if any(n.startswith(("credits_filtered", "unstable")) for n in flags):
            sub.flagged = "credits"       # multiple filtered lines warrant review
        out.append(sub)
    return out
