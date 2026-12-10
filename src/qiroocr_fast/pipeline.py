"""Decision-model and Lens pipeline without PaddleOCR.

1. Automatic zone detection (pixel statistics; decision model breaks ties among candidates).
2. Cheap text-mask time candidates (no OCR performed).
3. Decision model (QiroJudge, OneJev, or Laya Vision): text presence and contiguous fragment joining.
4. Google Lens reads each line (multiple worker processes in parallel).
5. Merging: same Lens reading or same text according to the decision model; truly repeated lines
   separated by an empty gap are not merged.
6. Frame-by-frame or mask boundary refinement when adjacent activity exists.
7. Export ASS/SRT and JSON report.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .engines import ROOT, LensMosaic, OneJev, QiroJudgeFastDecider
from .local_ocr import (
    FastKeyframeOcr,
    clean_segment_boxes,
    filter_frame_boxes,
    join_boxes_to_text,
)
from .postmerge import absorb_fragments
import cv2
import numpy as np

from .segment import (
    IndexedFrameGrabber,
    Segment,
    cached_scan,
    choose_zone,
    grab_frame_indices,
    grab_frames,
    grab_luma_windows,
    small_mask,
    text_mask,
    tight,
)
from qiroocr.extraction.timeline import RoiCache

CJK = re.compile(r"[㐀-鿿]")
PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》…—·,.!?;:'\"()\-~]")

DECIDERS = {
    "qirojudge": ("qirojudge", "v2"),
    "onejev-q8": ("onejev", "Q8_0"),
    "onejev-q6": ("onejev", "Q6_K"),
    "laya-modernvbert": ("laya", "thaitea/laya-vision-modernvbert-250m"),
    "laya-smolvlm": ("laya", "thaitea/laya-vision-smolvlm-256m"),
    "onejev-0.8b": ("onejev", "0.8b"),
    "onejev-4b": ("onejev", "4b"),
    "gemini": ("gemini", "gemini-decision-1"),      # Gemini API: no local server (crops are sent to Google)
}


def norm(t: str) -> str:
    return PUNCT.sub("", t)


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a and not b:
        return 1.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return 1 - row[-1] / max(len(a), len(b))


@dataclass
class Options:
    video: str
    rect: tuple | None = None      # None = automatic
    t0: float = 0.0
    t1: float | None = None
    out_dir: str | None = None
    decider: str = "onejev-q8"
    decider_url: str | None = None  # Already running server (otherwise started and stopped here)
    presence_min: float = 0.5
    tentative_min: float = 0.25    # Short uncertain candidates: accepted if Lens reads 1–3 characters
    split_changes: bool = True      # Split nearly identical consecutive lines within a segment
    prejoin_min: float = 0.9
    same_min: float = 0.95
    merge_gap_frames: int = 3
    identical_gap_frames: int = 15
    refine: bool = True
    refine_frames: int = 15
    refine_same: float = 0.8
    flow: str = "auto"            # "auto" ("qiro_hybrid" with qirojudge), "qiro_hybrid", "lens_first", or "model_first"
    lens_mode: str = "selective"  # "selective" (uncertain only), "all", or "offline" (100% local/VPS)
    device: str = "auto"          # "auto", "cpu" (CPU-only VPS), "dml", "cuda"
    pair_iou_skip: float = 0.06   # Adjacent events with masks this disjoint: distinct texts, skip query
    split_check: str = "lens"     # "lens": do first and last crops read the same? Query model only if they differ
    split_lens_sim: float = 0.85  # Minimum reading similarity to treat text as identical
    split_iou_skip: float = 0.86  # First and last crops with masks this similar: same text without querying
    scan_workers: int = 0         # 0 = auto based on available cores (multi-core VPS support)
    decider_threads: int = 4      # Concurrent requests to the decision model
    refine_mode: str = "mask"      # "mask": boundaries by mask (no queries); "model": frame by frame with model
    refine_contain: float = 0.85   # Minimum fraction of neighboring frame mask inside the line mask
    refine_ratio: float = 0.9     # Minimum area of that frame relative to line peak (fade legibility)
    absorb: bool = True           # Merge fade-in/fade-out fragments into the neighboring full reading
    absorb_gap: float = 0.3
    absorb_frag: float = 1.5
    lens_lang: str = "zh"
    lens_votes: int = 1
    lens_workers: int = 8
    lens_per_call: int = 1
    ocr_lang: str = "ch"
    require_cjk: bool = True
    clean_songs: bool = False      # Experimental (did not improve): clean ending lyrics
    song_lyrics: bool = True       # Include opening/ending lyrics (otherwise discard credit spans)
    remember_zone: bool = True     # Remember verified zone per series
    trust_zone_score: float = 0.6 # Minimum score to reuse the remembered zone without re-detecting
    ending_mode: bool = False      # Experimental (did not improve in tests): credit spans, baseline only
    ending_gap_s: float = 3.0
    simplified: bool = True        # Normalize traditional variants when the episode uses simplified Chinese
    use_cache: bool = True
    write_files: bool = True       # False: return lines only (used by the main app)
    style: dict = field(default_factory=dict)


def _log(cb, msg):
    (cb or print)(msg)


class Decider:
    """Start the decision-model server if needed and stop it on exit."""

    def __init__(self, name: str, url: str | None, use_cache: bool, is_cancelled=None, log=None, parallel: int = 1, device: str = "auto", lang: str = "ch"):
        self.parallel = parallel
        self.kind, self.arg = DECIDERS[name]
        self.name = name
        self.url = url or ("http://127.0.0.1:8000" if self.kind == "onejev" else "http://127.0.0.1:8011")
        if self.kind == "qirojudge":
            self.client = QiroJudgeFastDecider(device=device, use_cache=use_cache, is_cancelled=is_cancelled, lang=lang)
        else:
            self.client = OneJev(self.url, use_cache=use_cache,
                                 fmt={"gemini": "gemini"}.get(self.kind, "media"))
            self.client.is_cancelled = is_cancelled
            self.client.cache = self.client.cache.parent / f"onejev-lens-{name}"
            self.client.cache.mkdir(parents=True, exist_ok=True)
        self.runtime = self.proc = None
        self.is_cancelled, self.log = is_cancelled, log

    def __enter__(self):
        if self.kind in ("gemini", "qirojudge"):
            self.client.ping()          # no local HTTP server to start
            return self
        try:
            self.client.ping()
            if self.kind == "onejev" and self.arg.lower().split("_")[0] not in self.client.model.lower():
                raise RuntimeError(f"Port {self.url} serves {self.client.model}, not {self.name}")
            return self
        except OSError:
            pass
        if self.kind == "onejev":
            from qiroocr.validation.runtime import LocalRuntime
            size = self.arg if self.arg in ("0.8b", "2b", "4b") else "0.8b"
            quant = self.arg if self.arg.startswith("Q") else "Q8_0"
            self.runtime = LocalRuntime({"url": self.url, "backend": self.kind, "model": size, "quantization": quant, "parallel": self.parallel, "port_fallback": False},
                                        self.is_cancelled)
            self.runtime.start()
        else:
            port = self.url.rsplit(":", 1)[1]
            log = (ROOT / "reports" / f"laya-server-{port}.log").open("ab")
            self.proc = subprocess.Popen(
                [str(ROOT / "venv-laya/Scripts/python.exe"), str(ROOT / "scripts/laya_server.py"),
                 "--model", self.arg, "--port", port],
                cwd=ROOT, stdout=log, stderr=log, env={**os.environ, "PYTHONUTF8": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            until = time.monotonic() + 300
            while time.monotonic() < until:
                if self.proc.poll() is not None:
                    raise RuntimeError("The Laya server exited; see reports/laya-server-*.log")
                try:
                    urllib.request.urlopen(self.url + "/health", timeout=2).close()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("The Laya server did not start within 300 s")
        self.client.ping()
        return self

    def __exit__(self, *exc):
        if self.runtime:
            self.runtime.close()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


ZONES_FILE = ROOT / ".cache/onejev-lens-zones.json"


def series_key(video) -> str:
    """Filename without episode numbers: e.g., "[FHD] Series E12 V1" → "[FHD] Series E# V#"."""
    return re.sub(r"\d+", "#", Path(video).stem)


def pick_zone(video, oj, opt, log=None):
    """Automatic zone with per-series memory: remembered zone competes with detected zone; the higher-scoring one wins."""
    from .segment import score_rect
    mem = {}
    if opt.remember_zone and ZONES_FILE.exists():
        try:
            mem = json.loads(ZONES_FILE.read_text(encoding="utf-8"))
        except ValueError:
            mem = {}
    key = series_key(video)
    if key in mem and mem[key].get("score", 0) >= opt.trust_zone_score:
        # Series zone already verified with a good score: reuse without re-detecting (saves 5–15 s),
        # as long as it fits in this video.
        import av
        with av.open(str(video)) as c:
            vw, vh = c.streams.video[0].codec_context.width, c.streams.video[0].codec_context.height
        x, y, w, h = mem[key]["rect"]
        if x + w <= vw and y + h <= vh:
            _log(log, f"      remembered series zone {tuple(mem[key]['rect'])} (score {mem[key]['score']:.2f})")
            return tuple(int(v) for v in mem[key]["rect"])
    rect, score = choose_zone(str(video), oj.has_text, log, opt.t0, opt.t1, with_score=True)
    rect = tuple(int(v) for v in rect)
    if key in mem:
        old = tuple(mem[key]["rect"])
        if old != rect:
            old_score = score_rect(str(video), old, oj.has_text, opt.t0, opt.t1)
            _log(log, f"      remembered series zone {old}: {old_score:.2f} versus {score:.2f}")
            if old_score >= score:
                rect, score = old, old_score
    if opt.remember_zone and score >= 0.5:
        mem[key] = {"rect": list(rect), "score": round(score, 3)}
        ZONES_FILE.parent.mkdir(parents=True, exist_ok=True)
        ZONES_FILE.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")
    return rect


_LENS_TO_OCR = {"zh": "ch", "en": "en", "ja": "japan", "ko": "korean", "ru": "ru", "fr": "fr", "de": "german", "es": "es"}
_VALID_TEXT_RE = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u3400-\u9FFF\uAC00-\uD7AF]")


def _effective_lang_and_cjk(opt: Options) -> tuple[str, bool]:
    from qiroocr.extraction.onnx_ocr import normalize_lang
    lang = normalize_lang(opt.ocr_lang or "ch")
    if lang == "ch" and opt.lens_lang in _LENS_TO_OCR and opt.lens_lang != "zh":
        lang = _LENS_TO_OCR[opt.lens_lang]
    req_cjk = bool(opt.require_cjk and lang in ("ch", "chinese_cht", "japan"))
    return lang, req_cjk


def _has_valid_text(text: str, require_cjk: bool) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(CJK.search(t)) if require_cjk else bool(_VALID_TEXT_RE.search(t))


def run(opt: Options, log=None, is_cancelled=None, progress=None) -> dict:
    """Report progress via ``progress(phase, done, total, message)`` (same phases as main app: "prep", "lens", "validate")."""
    # The CPU OCR pool and the decoder pin OpenCV to one thread; restore the
    # caller's setting so a later Complete run in the same process is not slowed.
    prev_cv_threads = cv2.getNumThreads()
    try:
        return _run_body(opt, log, is_cancelled, progress)
    finally:
        cv2.setNumThreads(prev_cv_threads)


def _run_body(opt: Options, log=None, is_cancelled=None, progress=None) -> dict:
    if progress and log is None:
        log = lambda m: progress("prep", 0, 0, m.strip())
    stages: dict[str, float] = {}
    t_all = time.perf_counter()
    video = Path(opt.video)
    out_dir = Path(opt.out_dir) if opt.out_dir else video.parent
    if opt.write_files:
        out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{video.stem}.{opt.decider}-lens"
    lens_calls = lens_hits = 0
    lens_seconds = 0.0
    pair_checks = refined = 0

    eff_flow = ("qiro_hybrid" if opt.decider == "qirojudge" else "lens_first") if opt.flow == "auto" else opt.flow
    eff_scan_workers = opt.scan_workers or min(6, max(1, os.cpu_count() or 2))
    eff_lang, eff_require_cjk = _effective_lang_and_cjk(opt)
    local_ocr: FastKeyframeOcr | None = None

    with Decider(opt.decider, opt.decider_url, opt.use_cache, is_cancelled, log, device=opt.device, lang=eff_lang) as dec:
        oj = dec.client
        stages["decisor_arranque_s"] = time.perf_counter() - t_all
        _log(log, f"[1/6] Decision model: {oj.model} ({stages['decisor_arranque_s']:.1f}s)")

        t = time.perf_counter()
        rect = tuple(opt.rect) if opt.rect else pick_zone(video, oj, opt, log)
        stages["zona_s"] = time.perf_counter() - t
        _log(log, f"[2/6] Zone {rect} ({stages['zona_s']:.1f}s). Segmenting …")

        t = time.perf_counter()
        segs, fps, frames, activity, times, masks, hit = cached_scan(
            str(video), rect, opt.t0, opt.t1, cache_dir=ROOT / ".cache/onejev-lens-scan" if opt.use_cache else None,
            is_cancelled=is_cancelled, workers=eff_scan_workers)
        stages["segmentacion_s"] = time.perf_counter() - t
        _log(log, f"      {len(segs)} candidates in {frames} frames ({stages['segmentacion_s']:.1f}s{', cached' if hit else ''})")

        from qiroocr.extraction.hardware import detect_hardware
        ram_gb = float(detect_hardware().get("ram_gb", 8) or 8)
        cache_mb = min(768, max(96, int(ram_gb * 0.15 * 1024)))
        roi_cache = RoiCache(max_bytes=cache_mb * 1024 * 1024)
        zone_key = f"{rect[0]}:{rect[1]}:{rect[2]}:{rect[3]}"
        for s_item in segs:
            for kf, kcrop in s_item.crops.items():
                roi_cache.put(zone_key, int(kf), kcrop)
        shared_grabber = IndexedFrameGrabber(
            str(video), rect, times, max_gap_frames=120, roi_cache=roi_cache, zone_key=zone_key,
        )

        import av
        with av.open(str(video)) as c:
            vid_w = c.streams.video[0].codec_context.width

        def geom(s):
            # Position of the tight crop as a fraction of video width (for the centering filter).
            x0 = max(0, s.bbox[0] - 14)
            x1 = min(s.crops[s.best].shape[1], s.bbox[2] + 14)
            return ((rect[0] + x0) / vid_w, (x1 - x0) / vid_w)

        import statistics
        stat: dict = {}
        need_lens = not (eff_flow == "qiro_hybrid" and (opt.lens_mode == "offline" or opt.lens_workers <= 0))
        workers = ([LensMosaic(opt.lens_lang, use_cache=opt.use_cache, per_call=opt.lens_per_call)
                    for _ in range(max(1, opt.lens_workers))] if need_lens else [])

        def lens_read(lst):
            """Read segments in ``lst`` with Lens (multiple workers): populates s.text, s.lens_texts, and s.lines."""
            def read_bucket(w):
                idx = list(range(w, len(lst), len(workers)))
                frames = {k: [lst[k].best] + [f for f in sorted(lst[k].crops) if f != lst[k].best][:max(0, opt.lens_votes - 1)]
                          for k in idx}
                items_all = [(k, f) for k in idx for f in frames[k]]
                out = {}
                for c0 in range(0, len(items_all), 12):          # Process in chunks to report progress.
                    if is_cancelled and is_cancelled():
                        raise KeyboardInterrupt
                    items = items_all[c0:c0 + 12]
                    crops_ = [tight(lst[k].crops[f], lst[k].bbox) for k, f in items]
                    texts = workers[w].read_many(crops_, [geom(lst[k]) for k, _ in items])
                    for (k, f), t_, c, det in zip(items, texts, crops_, workers[w].last_details):
                        out.setdefault(k, []).append(t_)
                        if f == lst[k].best:
                            # Lines in zone coordinates (the tight crop may be upscaled).
                            x0, y0, x1, y1 = lst[k].bbox
                            top = max(0, y0 - 14)
                            orig_h = min(lst[k].crops[f].shape[0], y1 + 14) - top
                            sc = c.shape[0] / max(1, orig_h)
                            lst[k].lines = [{"text": d["text"], "cy": None if d["cy"] is None else top + d["cy"] / sc,
                                             "h": None if d["h"] is None else d["h"] / sc} for d in det]
                            lst[k].raw_n = len(det)
                    done[0] += len(items)
                    if progress:
                        progress("lens", min(done[0], total_reads), total_reads, "")
                return out

            results = {}
            done = [0]
            total_reads = len(lst) * max(1, opt.lens_votes)
            with ThreadPoolExecutor(len(workers)) as pool:
                for part in pool.map(read_bucket, range(len(workers))):
                    results.update(part)
            if is_cancelled and is_cancelled():
                raise KeyboardInterrupt
            # Multi-line crops: read another frame of the same line and retain only lines that repeat.
            # Dialogue/lyrics stay still; scrolling credits do not.
            multi = [k for k, s in enumerate(lst) if len(getattr(s, "lines", [])) > 1 and len(s.crops) > 1]
            if multi:
                others = [max((f for f in lst[k].crops if f != lst[k].best), key=lambda f: abs(f - lst[k].best))
                          for k in multi]
                second = workers[0].read_many([tight(lst[k].crops[f], lst[k].bbox) for k, f in zip(multi, others)])
                for k, t2 in zip(multi, second):
                    again = {norm(x) for x in t2.split("\n") if norm(x)}
                    stable = [l for l in lst[k].lines if norm(l["text"]) in again]
                    if stable and len(stable) < len(lst[k].lines):
                        lst[k].notes.append(f"unstable_lines={len(lst[k].lines) - len(stable)}")
                        lst[k].lines = stable
                        results[k] = ["\n".join(l["text"] for l in stable)] + results[k][1:]
            # Typical dialogue baseline for this episode (single-line readings); computed on the
            # first batch and reused later.
            if "h" not in stat:
                singles = [s.lines[0] for s in lst if len(getattr(s, "lines", [])) == 1 and s.lines[0]["h"]]
                stat["h"] = statistics.median(l["h"] for l in singles) if len(singles) >= 10 else None
                stat["cy"] = statistics.median(l["cy"] for l in singles) if stat["h"] else None
            med_h, med_cy = stat["h"], stat["cy"]
            for k, s in enumerate(lst):
                s.lens_texts = results.get(k, [""])
                lines = getattr(s, "lines", [])
                if med_h and lines and all(l["h"] for l in lines):
                    # Discard lines of a different font size or far from the dialogue baseline
                    # (credits crossing the zone during the ending). A lone line is discarded
                    # only if it fails both checks.
                    if len(lines) > 1:
                        keep = [l for l in lines if 0.7 * med_h <= l["h"] <= 1.45 * med_h
                                and abs(l["cy"] - med_cy) <= 1.3 * med_h]
                    else:
                        l = lines[0]
                        off_size = not 0.6 * med_h <= l["h"] <= 1.6 * med_h
                        keep = [] if off_size and abs(l["cy"] - med_cy) > 1.5 * med_h else lines
                    if len(keep) < len(lines):
                        s.notes.append(f"credits_filtered={len(lines) - len(keep)}")
                        # If no dialogue line remains, the crop held credits only: discard it.
                        s.lens_texts = ["\n".join(l["text"] for l in keep)] + (s.lens_texts[1:] if keep else [])
                texts = [x for x in dict.fromkeys(s.lens_texts) if x]
                if len(texts) > 1:
                    s.text, p = oj.pick(tight(s.crops[s.best], s.bbox), texts)
                    s.notes.append(f"pick={p:.2f}")
                else:
                    s.text = texts[0] if texts else ""

        def lens_raw(pairs):
            """Lens text for individual (segment, frame) crops, distributed across workers."""
            out = [""] * len(pairs)

            def job(w):
                idx = list(range(w, len(pairs), len(workers)))
                if not idx:
                    return {}
                crops_ = [tight(pairs[i][0].crops[pairs[i][1]], pairs[i][0].bbox) for i in idx]
                texts = workers[w].read_many(crops_, [geom(pairs[i][0]) for i in idx])
                return dict(zip(idx, texts))

            with ThreadPoolExecutor(len(workers)) as pool:
                for part in pool.map(job, range(len(workers))):
                    for i, t_ in part.items():
                        out[i] = t_
            return out

        def lens_same_check(lst):
            """Decide 'same text from start to end' per segment without querying the model:
            nearly identical masks, or Lens reads the same text in the first and last crop.
            Returns {id(seg): 1.0}; remaining cases (different, empty, or multi-line) go to the model."""
            gh, gw = rect[3] // 4, rect[2] // 4
            same: dict = {}
            need = []
            for s_ in lst:
                fr = sorted(s_.crops)
                if len(fr) < 2 or s_.end - s_.start < 6:
                    continue
                ma = np.unpackbits(masks[fr[0]])[:gh * gw].astype(bool)
                mb = np.unpackbits(masks[fr[-1]])[:gh * gw].astype(bool)
                if (ma & mb).sum() / max(1, (ma | mb).sum()) >= opt.split_iou_skip:
                    same[id(s_)] = 1.0
                    continue
                if len(getattr(s_, "lines", [])) > 1:
                    continue
                need += [(s_, f) for f in (fr[0], fr[-1]) if f != s_.best]
            texts = dict(zip(((id(a), f) for a, f in need), lens_raw(need)))
            for s_ in lst:
                if id(s_) in same:
                    continue
                fr = sorted(s_.crops)
                if len(fr) < 2 or s_.end - s_.start < 6 or len(getattr(s_, "lines", [])) > 1:
                    continue
                a, b = (s_.text if f == s_.best else texts.get((id(s_), f), "") for f in (fr[0], fr[-1]))
                if a and b and similarity(a, b) >= opt.split_lens_sim:
                    same[id(s_)] = 1.0
            stages["lecturas_cambio"] = len(need)
            return same

        try:
            if eff_flow == "qiro_hybrid":
                local_ocr = FastKeyframeOcr(device=opt.device, lang=eff_lang)
                kept = _run_qiro_hybrid(
                    segs, oj, ocr=local_ocr,
                    video=str(video), rect=rect, times=times, masks=masks, activity=activity, fps=fps,
                    lens_read=lens_read, has_workers=bool(workers),
                    opt=opt, stages=stages, log=log,
                    eff_lang=eff_lang, eff_require_cjk=eff_require_cjk,
                    grabber=shared_grabber,
                )
            elif eff_flow == "lens_first":
                # Lens reads all candidates (network, in parallel), and QiroJudge validates presence and rescues misses.
                t = time.perf_counter()
                _log(log, f"[3/6] Google Lens on {len(segs)} candidates ({opt.lens_workers} processes) …")
                lens_read(segs)
                stages["lens_s"] = time.perf_counter() - t
                if hasattr(oj, "has_text_batch"):
                    kept = _apply_qirojudge_visual_gate(segs, oj, opt, log)
                else:
                    kept = [s for s in segs if _has_valid_text(s.text, eff_require_cjk)]
                n_joined = len(kept)
                t = time.perf_counter()
                calls0 = oj.calls
                if opt.split_changes:
                    use_local_fast = hasattr(oj, "has_text_batch")
                    pre = {}
                    if opt.split_check == "lens":
                        t_c = time.perf_counter()
                        pre = lens_same_check(kept)
                        stages["split_lens_s"] = time.perf_counter() - t_c
                    kept, n_split = split_changes(kept, oj, str(video), rect, times, fps,
                                                  threads=1 if use_local_fast else opt.decider_threads,
                                                  masks=masks, iou_skip=opt.split_iou_skip, pre_same=pre)
                    if n_split:
                        _log(log, f"      {n_split} text changes within segments (similar consecutive lines)")
                    unread = [s for s in kept if not s.lens_texts]
                    if unread:
                        t_l = time.perf_counter()
                        lens_read(unread)
                        stages["lens_s"] += time.perf_counter() - t_l
                        if use_local_fast:
                            unread_kept = _apply_qirojudge_visual_gate(unread, oj, opt, log)
                            unread_ids = {id(u) for u in unread}
                            unread_ok = {id(u) for u in unread_kept}
                            kept = [s for s in kept if id(s) not in unread_ids or id(s) in unread_ok]
                        else:
                            kept = [s for s in kept if _has_valid_text(s.text, eff_require_cjk)]
                stages["decisor_presencia_s"] = time.perf_counter() - t
                split_calls = stages["consultas_split"] = oj.calls - calls0
                _log(log, f"      {n_joined}/{len(segs)} with text → {len(kept)} after splitting changes ({split_calls} queries)")
            else:
                t = time.perf_counter()
                kept = []

                def presence(s):
                    if is_cancelled and is_cancelled():
                        raise KeyboardInterrupt
                    crop = tight(s.crops[s.best], s.bbox)
                    s.has_text = oj.has_text(crop)
                    if s.has_text < opt.presence_min and crop.shape[1] < 3 * crop.shape[0]:
                        # One or two characters: without context the model hesitates; retry with a wider strip.
                        x0, y0, x1, y1 = s.bbox
                        s.has_text = max(s.has_text, oj.has_text(tight(s.crops[s.best], (max(0, x0 - 160), y0, x1 + 160, y1))))
                        s.notes.append(f"wide_presence={s.has_text:.2f}")
                    return crop

                with ThreadPoolExecutor(max(1, opt.decider_threads)) as pool:
                    crops_ = list(pool.map(presence, segs))
                stages["presencia_s"] = time.perf_counter() - t
                for s, crop in zip(segs, crops_):
                    if s.has_text >= opt.presence_min:
                        kept.append(s)
                    elif s.has_text >= opt.tentative_min and crop.shape[1] < 3 * crop.shape[0]:
                        # One or two characters with uncertain presence: decide once Lens reads them.
                        s.notes.append("tentative")
                        kept.append(s)
                joined: list[Segment] = []
                for s in kept:
                    if joined and s.start - joined[-1].end - 1 <= opt.merge_gap_frames:
                        p = joined[-1]
                        same = oj.same_text(tight(p.crops[p.best], p.bbox), tight(s.crops[s.best], s.bbox))
                        if same >= opt.prejoin_min:
                            if (s.end - s.start) > (p.end - p.start):
                                p.crops, p.best, p.bbox = s.crops, s.best, s.bbox
                            p.end, p.t_end = s.end, s.t_end
                            p.has_text = max(p.has_text, s.has_text)
                            p.notes.append(f"prejoin(same={same:.2f})")
                            continue
                    joined.append(s)
                n_joined = len(joined)
                stages["prejoin_s"] = time.perf_counter() - t - stages["presencia_s"]
                if opt.split_changes:
                    joined, n_split = split_changes(joined, oj, str(video), rect, times, fps, threads=opt.decider_threads)
                    if n_split:
                        _log(log, f"      {n_split} text changes within segments (similar consecutive lines)")
                stages["decisor_presencia_s"] = time.perf_counter() - t
                _log(log, f"[3/6] {len(kept)}/{len(segs)} with text → {n_joined} after joining fragments → {len(joined)} after splitting changes")
                kept = joined
                t = time.perf_counter()
                _log(log, f"[4/6] Google Lens ({opt.lens_workers} processes) …")
                lens_read(kept)
                stages["lens_s"] = time.perf_counter() - t
                for s in kept:
                    if "tentative" in s.notes and (
                        not _has_valid_text(s.text, eff_require_cjk)
                        or (eff_require_cjk and not (1 <= len(CJK.findall(s.text)) <= 3))
                        or (not eff_require_cjk and len(re.sub(r"\s+", "", s.text)) > 16)
                    ):
                        s.text = ""
        finally:
            for w in workers:
                lens_calls += w.calls
                lens_hits += w.cache_hits
                lens_seconds += w.seconds
                w.close()
            if sys.exc_info()[0] is not None:
                shared_grabber.__exit__(None, None, None)
        # Lens sometimes returns traditional variants; if the episode is simplified Chinese,
        # normalize all to simplified.
        if opt.simplified and eff_require_cjk:
            try:
                from opencc import OpenCC
                _t2s = OpenCC("t2s").convert
            except ImportError:
                from qiroocr.extraction.postprocess import fold as _t2s
            body = "".join(s.text for s in kept)
            changed = sum(a != b for a, b in zip(body, _t2s(body)))
            if body and changed / max(1, len(CJK.findall(body))) < 0.2:
                for s in kept:
                    t2 = _t2s(s.text)
                    if t2 != s.text:
                        s.notes.append("t2s")
                        s.text = t2

        t = time.perf_counter()
        _log(log, "[5/6] Merging …")
        events = [s for s in kept if _has_valid_text(s.text, eff_require_cjk)]
        if eff_require_cjk:
            events = _strip_recurring_edge_affix(events, fps)
        # Credit spans (ending, sometimes opening): their lines are tagged as possible lyrics.
        song = credit_spans(kept, fps)
        song_times = [[float(times[a]), float(times[min(b, len(times) - 1)])] for a, b in song]
        for s in events:
            if any(a <= s.start <= b for a, b in song):
                s.notes.append("song_span")
        if not opt.song_lyrics and song:
            before = len(events)
            events = [s for s in events if "song_span" not in s.notes]
            _log(log, f"      without song lyrics: {before - len(events)} lines discarded in {len(song)} segment(s)")
        spans = credit_spans(kept, fps) if opt.ending_mode else []
        if spans:
            events = ending_filter(events, spans, fps, stat.get("cy"), stat.get("h"), log)
        in_span = lambda s: any(a <= s.start <= b for a, b in spans)
        # Batch pre-check of short gaps between identical/similar lines in hybrid mode
        # to avoid merging two genuine appearances separated by an empty gap.
        gap_continuity: dict[tuple[int, int], bool] = {}
        if eff_flow == "qiro_hybrid" and local_ocr is not None and len(events) >= 2:
            gap_jobs: list[tuple[int, int, int, str, tuple]] = []
            for idx_e in range(1, len(events)):
                pe, se = events[idx_e - 1], events[idx_e]
                gap = se.start - pe.end - 1
                if 1 <= gap <= opt.identical_gap_frames and similarity(pe.text, se.text) >= 0.90:
                    mid_f = (pe.end + 1 + se.start - 1) // 2
                    gap_jobs.append((pe.end, se.start, mid_f, pe.text, pe.bbox))
            if gap_jobs:
                gap_frames = shared_grabber.get_many([j[2] for j in gap_jobs])
                roi_items = [(gap_frames.get(j[2]), j[4]) for j in gap_jobs]
                roi_res = local_ocr.read_roi_texts(roi_items)
                for (pe_end, se_start, _mf, p_txt, _bb), (g_txt, g_conf) in zip(gap_jobs, roi_res):
                    has_same = bool(g_txt and similarity(g_txt, p_txt) >= 0.72 and g_conf >= 0.62)
                    gap_continuity[(pe_end, se_start)] = has_same

        merged: list[Segment] = []
        gh, gw = rect[3] // 4, rect[2] // 4
        empty_px = 4 if eff_flow == "qiro_hybrid" else 12
        for s in events:
            if merged:
                p = merged[-1]
                gap = s.start - p.end - 1
                sim = similarity(p.text, s.text)
                if eff_flow == "qiro_hybrid":
                    gap_empty = gap > 0 and not gap_continuity.get((p.end, s.start), False)
                    if sim >= 0.999 and in_span(p) and in_span(s) and gap <= opt.ending_gap_s * fps:
                        gap_empty = False
                        gap = min(gap, opt.identical_gap_frames)
                    should_try_merge = (gap <= 0) or (sim >= 0.90 and gap <= opt.identical_gap_frames and not gap_empty)
                else:
                    gap_empty = gap > 0 and int(activity[p.end + 1:s.start].max(initial=0)) < empty_px
                    if sim >= 0.999 and in_span(p) and in_span(s) and gap <= opt.ending_gap_s * fps:
                        gap_empty = False   # Rejoin ending lyrics split by scrolling credits.
                        gap = min(gap, opt.identical_gap_frames)
                    should_try_merge = gap <= opt.merge_gap_frames or (sim >= 0.999 and gap <= opt.identical_gap_frames and not gap_empty)
                if should_try_merge:
                    same = None
                    short_fade_tail = (
                        gap <= 0
                        and min(p.end - p.start + 1, s.end - s.start + 1) <= 5
                        and max(p.end - p.start + 1, s.end - s.start + 1) >= 10
                        and sim >= 0.74
                    )
                    if sim < 0.999 and not short_fade_tail:
                        ma = np.unpackbits(masks[p.best])[:gh * gw].astype(bool)
                        mb = np.unpackbits(masks[s.best])[:gh * gw].astype(bool)
                        if (ma & mb).sum() / max(1, (ma | mb).sum()) <= opt.pair_iou_skip:
                            same = 0.0     # Nearly disjoint masks: distinct text, no model query needed.
                        else:
                            pair_checks += 1
                            same = oj.same_text(tight(p.crops[p.best], p.bbox), tight(s.crops[s.best], s.bbox))
                    if short_fade_tail or (sim >= 0.999 and not gap_empty) or (same is not None and same >= opt.same_min and sim >= 0.5) \
                            or (same or 0) >= 0.95:
                        main, other = (p, s) if (p.end - p.start) >= (s.end - s.start) else (s, p)
                        if sim < 0.999 and not short_fade_tail:
                            main.text, _ = oj.pick(tight(main.crops[main.best], main.bbox),
                                                   list(dict.fromkeys([main.text, other.text])))
                        p.end, p.t_end = s.end, s.t_end
                        p.text, p.crops, p.best, p.bbox = main.text, main.crops, main.best, main.bbox
                        p.notes.append(f"merged(sim={sim:.2f},same={same})")
                        continue
            merged.append(s)
        if song and opt.song_lyrics and opt.clean_songs:
            before = len(merged)
            merged = clean_song_spans(merged, song, fps)
            _log(log, f"      credit segments: {before} → {len(merged)} lines after keeping the lyrics")
        stages["fusion_s"] = time.perf_counter() - t
        stages["consultas_fusion"] = pair_checks

        # 6 - Boundaries: if adjacent activity right before start or after end does not belong to
        # another line, step frame by frame asking the model whether it is still the same text.
        t = time.perf_counter()
        if opt.refine and (opt.refine_mode == "hybrid" or (opt.refine_mode == "model" and hasattr(oj, "has_text_batch"))):
            _log(log, "[6/6] Refining boundaries (mask + QiroJudge) …")
            refined = refine_by_masks(merged, activity, masks, rect, times, fps, opt)
            refined += refine_by_qirojudge_edges(merged, activity, str(video), rect, times, fps, oj, opt)
        elif opt.refine and opt.refine_mode == "mask":
            if eff_flow == "qiro_hybrid" and local_ocr is not None:
                _log(log, "[6/6] Pinpointing exact boundaries (OCR + QiroJudge) …")
                refined = pinpoint_exact_boundaries(
                    merged, str(video), rect, times, fps, local_ocr, oj,
                    activity=activity, grabber=shared_grabber,
                )
            elif eff_flow == "qiro_hybrid":
                _log(log, "[6/6] Pinpointing exact boundaries via stroke template …")
                refined = refine_by_masks(
                    merged, activity, masks, rect, times, fps, opt,
                    min_pixels=4, ratio_override=min(opt.refine_ratio, 0.45), contain_override=min(opt.refine_contain, 0.78),
                )
                refined += snap_exact_boundaries(merged, str(video), rect, times, fps)
            else:
                _log(log, "[6/6] Refining boundaries by mask …")
                refined = refine_by_masks(merged, activity, masks, rect, times, fps, opt)
        elif opt.refine:
            _log(log, "[6/6] Refining boundaries …")
            for i, s in enumerate(merged):
                prev_end = merged[i - 1].end if i else -1
                next_start = merged[i + 1].start if i + 1 < len(merged) else len(times)
                lo = max(prev_end + 1, s.start - opt.refine_frames)
                hi = min(next_start - 1, s.end + opt.refine_frames)
                sides = []
                before = []
                for f in range(s.start - 1, lo - 1, -1):     # Only activity contiguous with the boundary.
                    if activity[f] < 12:
                        break
                    before.append(f)
                after = []
                for f in range(s.end + 1, hi + 1):
                    if activity[f] < 12:
                        break
                    after.append(f)
                if before:
                    sides.append(("start", before))
                if after:
                    sides.append(("end", after))
                if not sides:
                    continue
                ref = tight(s.crops[s.best], s.bbox)
                for side, cand in sides:
                    grabbed = grab_frames(str(video), rect, times, sorted(float(times[f]) for f in cand))
                    moved = 0
                    for f in cand:
                        crop = grabbed.get(round(float(times[f]), 4))
                        if crop is None or oj.same_text(tight(crop, s.bbox), ref) < opt.refine_same:
                            break
                        if side == "start":
                            s.start, s.t_start = f, float(times[f])
                        else:
                            s.end = f
                            s.t_end = float(times[f + 1]) if f + 1 < len(times) else float(times[f]) + 1 / fps
                        moved += 1
                    if moved:
                        refined += 1
                        s.notes.append(f"refine_{side}={moved}")
        stages["bordes_s"] = time.perf_counter() - t
        shared_grabber.__exit__(None, None, None)
        oj_stats = {"model": oj.model, "calls": oj.calls, "cache_hits": oj.cache_hits, "seconds": round(oj.seconds, 2)}

    half = 0.5 / fps
    rows = [{"start": max(0.0, s.t_start - half), "end": max(0.0, s.t_end - half), "text": s.text,
             "t_start": float(s.t_start), "t_end": float(s.t_end), "frames": [s.start, s.end], "has_text": round(s.has_text, 3),
             "lens": s.lens_texts, "notes": s.notes} for s in merged]
    n_before = len(rows)
    if opt.absorb:
        if eff_flow == "qiro_hybrid":
            rows = absorb_fragments(rows, gap=0.06, max_frag=0.16)
        else:
            rows = absorb_fragments(rows, gap=opt.absorb_gap, max_frag=opt.absorb_frag)
        _log(log, f"      {n_before - len(rows)} fragments absorbed by the neighboring full reading")
    ass = out_dir / f"{stem}.ass"
    srt = out_dir / f"{stem}.srt"
    if opt.write_files:
        write_ass(ass, rows, opt.style)
        write_srt(srt, rows)
    stages["total_s"] = time.perf_counter() - t_all
    report = {"video": str(video), "decider": opt.decider, "rect": list(rect), "window": [opt.t0, opt.t1],
              "fps": fps, "frames": frames, "candidates": len(segs), "with_text": len(kept),
              "events": len(rows), "pair_checks": pair_checks, "refined_borders": refined,
              "song_spans_s": song_times,
              "decision_model": oj_stats,
              "lens": {"calls": lens_calls, "cache_hits": lens_hits, "seconds": round(lens_seconds, 2),
                       "workers": opt.lens_workers},
              "stages": {k: round(v, 2) for k, v in stages.items()},
              "ass": str(ass), "srt": str(srt), "lines": rows}
    if opt.write_files:
        rep = out_dir / f"{stem}.report.json"
        rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["report"] = str(rep)
    _log(log, f"Done: {len(rows)} lines in {stages['total_s']:.1f}s" + (f" → {ass}" if opt.write_files else ""))
    return report


def refine_by_masks(merged, activity, masks, rect, times, fps, opt, min_pixels=12, ratio_override=None, contain_override=None):
    """Refine boundaries without queries or re-decoding: adjacent active frames
    (fade-ins/fade-outs) are added while their mask stays inside the line mask.
    A fade illuminates only part of the strokes, so its mask is a subset; a different
    subsequent line leaves most of its pixels outside."""
    gh, gw = rect[3] // 4, rect[2] // 4
    kernel = np.ones((5, 5), np.uint8)
    refined = 0
    min_ratio = float(opt.refine_ratio if ratio_override is None else ratio_override)
    min_contain = float(opt.refine_contain if contain_override is None else contain_override)

    def ok(f, ref):
        m = np.unpackbits(masks[f])[:gh * gw].reshape(gh, gw).astype(bool)
        n = int(m.sum())
        return n > 0 and (m & ref).sum() / n >= min_contain

    for i, s in enumerate(merged):
        prev_end = merged[i - 1].end if i else -1
        next_start = merged[i + 1].start if i + 1 < len(merged) else len(times)
        lo = max(prev_end + 1, s.start - opt.refine_frames)
        hi = min(next_start - 1, s.end + opt.refine_frames)
        ref = None
        peak = int(activity[s.start:s.end + 1].max(initial=0))     # Mask area of the full line.
        for side in ("start", "end"):
            frames = range(s.start - 1, lo - 1, -1) if side == "start" else range(s.end + 1, hi + 1)
            for f in frames:
                if activity[f] < min_pixels:
                    break
                if ref is None:
                    gray = cv2.cvtColor(s.crops[s.best], cv2.COLOR_BGR2GRAY)
                    ref = cv2.dilate(small_mask(text_mask(gray)).astype(np.uint8), kernel).astype(bool)
                if activity[f] < min_ratio * peak or not ok(f, ref):
                    break
                if side == "start":
                    s.start, s.t_start = f, float(times[f])
                else:
                    s.end = f
                    s.t_end = float(times[f + 1]) if f + 1 < len(times) else float(times[f]) + 1 / fps
                s.notes.append(f"mask_{side}")
                refined += 1
    return refined


def _apply_qirojudge_visual_gate(segs: list[Segment], oj, opt: Options, log=None) -> list[Segment]:
    """Visually validate Lens readings, rescue misses via local CTC, and filter promo/noise."""
    from qiroocr.validation.noise import _PROMO_NOISE_RE
    if not segs:
        return []
    _eff_lang, eff_require_cjk = _effective_lang_and_cjk(opt)
    crops = [tight(s.crops[s.best], s.bbox) for s in segs]
    preds = oj.has_text_batch(crops)

    rescue_idx = [
        i for i, (s, p) in enumerate(zip(segs, preds))
        if not _has_valid_text(s.text, eff_require_cjk)
        and (s.end - s.start + 1) >= 3
        and p.has_text >= 0.78
        and p.kind == "dialogue"
    ]
    rescued_map: dict[int, tuple[str, float]] = {}
    if rescue_idx and hasattr(oj, "read_ctc_batch"):
        res_ctc = oj.read_ctc_batch([crops[i] for i in rescue_idx])
        for i, (txt, conf) in zip(rescue_idx, res_ctc):
            if conf >= 0.88 and _has_valid_text(txt, eff_require_cjk) and (not eff_require_cjk or len(CJK.findall(txt)) >= 2) and txt.strip():
                rescued_map[i] = (txt.strip(), conf)

    kept: list[Segment] = []
    n_rescued = n_rejected = 0
    for i, (s, crop, pred) in enumerate(zip(segs, crops, preds)):
        s.has_text = float(pred.has_text)
        if i in rescued_map:
            s.text = rescued_map[i][0]
            s.lens_texts = [s.text]
            s.notes.append(f"ctc_rescue={rescued_map[i][1]:.2f}")
            n_rescued += 1
        if not _has_valid_text(s.text, eff_require_cjk):
            continue

        dur = s.end - s.start + 1
        compact = re.sub(r"\s+", "", s.text)
        cjk_n = len(CJK.findall(s.text))
        if _PROMO_NOISE_RE.search(compact):
            n_rejected += 1
            continue
        # Conservative: never discard a valid Lens reading with >=2 CJK chars across >=3 frames.
        short_weak = (cjk_n <= 1) if eff_require_cjk else (len(compact) <= 1)
        if dur <= 2 and short_weak and pred.kind == "empty" and pred.has_text < 0.35:
            n_rejected += 1
            continue
        if eff_require_cjk and cjk_n == 0 and pred.kind != "dialogue" and pred.has_text < 0.55:
            n_rejected += 1
            continue
        if not eff_require_cjk and pred.kind == "empty" and pred.has_text < 0.25 and len(compact) <= 3:
            n_rejected += 1
            continue

        # Cross-check with local CTC if Lens returned mixed/noisy text without a CJK majority.
        if eff_require_cjk and hasattr(oj, "read_ctc") and len(compact) >= 3 and cjk_n / len(compact) < 0.55:
            ctc_txt, ctc_conf = oj.read_ctc(crop)
            ctc_cjk = len(CJK.findall(ctc_txt))
            if ctc_conf >= 0.92 and ctc_cjk >= 2 and similarity(ctc_txt, s.text) < 0.5:
                s.text = ctc_txt.strip()
                s.notes.append("ctc_fix")
        kept.append(s)

    if log and (n_rescued or n_rejected):
        _log(log, f"      QiroJudge filter/rescue: {n_rescued} rescued by CTC, {n_rejected} discarded")
    return kept


def _strip_recurring_edge_affix(events: list[Segment], fps: float) -> list[Segment]:
    """Strip recurring corner prefixes or suffixes (e.g., repeated badges) concatenated by Lens."""
    if len(events) < 4:
        return events
    fps = fps or 25.0
    aff_partners: dict[str, set[str]] = {}
    aff_times: dict[str, list[float]] = {}
    standalone_norms: set[str] = {norm(s.text) for s in events if 1 <= len(norm(s.text)) <= 6}

    for s in events:
        tokens = re.split(r"[\s\n]+", s.text.strip())
        if len(tokens) < 2:
            continue
        for cand_pos in (0, -1):
            tok = tokens[cand_pos].strip()
            nt = norm(tok)
            rest = " ".join(tokens[1:] if cand_pos == 0 else tokens[:-1]).strip()
            nr = norm(rest)
            if 1 <= len(nt) <= 6 and len(nr) >= 3 and nt != nr:
                aff_partners.setdefault(nt, set()).add(nr)
                aff_times.setdefault(nt, []).append(float(s.t_start))

    bad_affixes: set[str] = set()
    for nt, partners in aff_partners.items():
        ts = aff_times.get(nt, [])
        span = (max(ts) - min(ts)) if ts else 0.0
        if (len(partners) >= 4 and span >= 8.0) or (nt in standalone_norms and len(partners) >= 3 and span >= 4.0):
            bad_affixes.add(nt)

    if not bad_affixes:
        return events

    out: list[Segment] = []
    for s in events:
        if norm(s.text) in bad_affixes:
            continue
        lines_out = []
        changed = False
        for raw_line in s.text.split("\n"):
            tokens = [t for t in re.split(r"\s+", raw_line.strip()) if t]
            if not tokens:
                continue
            if len(tokens) >= 2 and norm(tokens[0]) in bad_affixes:
                tokens = tokens[1:]
                changed = True
            if len(tokens) >= 2 and norm(tokens[-1]) in bad_affixes:
                tokens = tokens[:-1]
                changed = True
            if len(tokens) == 1 and norm(tokens[0]) in bad_affixes:
                changed = True
                continue
            if tokens:
                lines_out.append(" ".join(tokens))
        new_txt = "\n".join(lines_out).strip()
        if not new_txt:
            continue
        if changed and new_txt != s.text:
            s.text = new_txt
            s.notes.append("badge_stripped")
        out.append(s)
    return out


def refine_by_qirojudge_edges(merged: list[Segment], activity, video: str, rect, times, fps: float, oj, opt: Options, window: int = 4) -> int:
    """Fine-tune ±window frames around boundaries in a single sequential pass with QiroJudge."""
    if not merged:
        return 0
    jobs: list[tuple[int, str, list[int]]] = []
    wanted: set[float] = set()
    for idx, s in enumerate(merged):
        prev_end = merged[idx - 1].end if idx else -1
        next_start = merged[idx + 1].start if idx + 1 < len(merged) else len(times)
        lo = max(prev_end + 1, s.start - window)
        hi = min(next_start - 1, s.end + window)
        before = []
        for f in range(s.start - 1, lo - 1, -1):
            if activity[f] < 12:
                break
            before.append(f)
            wanted.add(float(times[f]))
        after = []
        for f in range(s.end + 1, hi + 1):
            if activity[f] < 12:
                break
            after.append(f)
            wanted.add(float(times[f]))
        if before:
            jobs.append((idx, "start", before))
        if after:
            jobs.append((idx, "end", after))
    if not jobs:
        return 0
    # Group timestamps separated by >3s into clusters to avoid decoding the whole video continuously.
    grabbed: dict = {}
    sorted_t = sorted(wanted)
    cluster: list[float] = []
    for ts in sorted_t:
        if cluster and (ts - cluster[-1]) > 3.0:
            grabbed.update(grab_frames(video, rect, times, cluster))
            cluster = []
        cluster.append(ts)
    if cluster:
        grabbed.update(grab_frames(video, rect, times, cluster))
    refined = 0
    for idx, side, cand in jobs:
        s = merged[idx]
        ref = tight(s.crops[s.best], s.bbox)
        moved = 0
        for f in cand:
            crop = grabbed.get(round(float(times[f]), 4))
            if crop is None or oj.same_text(tight(crop, s.bbox), ref) < opt.refine_same:
                break
            if side == "start":
                s.start, s.t_start = f, float(times[f])
            else:
                s.end = f
                s.t_end = float(times[f + 1]) if f + 1 < len(times) else float(times[f]) + 1 / fps
            moved += 1
        if moved:
            refined += 1
            s.notes.append(f"qiro_refine_{side}={moved}")
    return refined


def snap_exact_boundaries(merged: list[Segment], video: str, rect, times, fps: float,
                          window: int = 6, luma_map: dict[int, np.ndarray] | None = None) -> int:
    """Fine-tune ±window frames at each boundary using stroke template + local contrast (pure NumPy)."""
    if not merged or len(times) == 0:
        return 0
    kernel = np.ones((5, 5), np.uint8)
    templates: dict[int, tuple] = {}
    wanted: set[int] = set()

    for idx, s in enumerate(merged):
        ref_bgr = s.crops.get(s.best)
        if ref_bgr is None or ref_bgr.size == 0:
            continue
        rh, rw = ref_bgr.shape[:2]
        x0, y0, x1, y1 = s.bbox
        x0 = max(0, min(rw - 1, int(x0)))
        y0 = max(0, min(rh - 1, int(y0)))
        x1 = max(x0 + 1, min(rw, int(x1)))
        y1 = max(y0 + 1, min(rh, int(y1)))
        if (x1 - x0) < 8 or (y1 - y0) < 8:
            continue
        ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
        p85 = max(140.0, float(np.percentile(ref_gray, 85)))
        fg = ref_gray >= p85
        if int(fg.sum()) < 12:
            continue
        bg = cv2.dilate(fg.astype(np.uint8), kernel).astype(bool) & (~fg)
        if not bg.any():
            continue
        ref_contrast = float(ref_gray[fg].mean() - ref_gray[bg].mean())
        if ref_contrast < 18.0:
            continue
        ref_zm = ref_gray.astype(np.float32) - float(ref_gray.mean())
        ref_norm = float(np.linalg.norm(ref_zm)) + 1e-6
        templates[idx] = (x0, y0, x1, y1, fg, bg, ref_contrast, ref_zm, ref_norm)

        prev_end = merged[idx - 1].end if idx else -1
        next_start = merged[idx + 1].start if idx + 1 < len(merged) else len(times)
        lo_s = max(prev_end + 1, s.start - window)
        hi_s = min(s.end, s.start + window)
        lo_e = max(s.start, s.end - window)
        hi_e = min(next_start - 1, s.end + window)
        wanted.update(range(lo_s, hi_s + 1))
        wanted.update(range(lo_e, hi_e + 1))

    if not templates or not wanted:
        return 0
    if luma_map is None:
        luma_map = grab_luma_windows(video, rect, times, sorted(wanted))
    if not luma_map:
        return 0

    def is_present(f: int, tpl, strong: bool = False) -> tuple[bool, float]:
        lm = luma_map.get(f)
        if lm is None:
            return False, 0.0
        x0, y0, x1, y1, fg, bg, ref_contrast, ref_zm, ref_norm = tpl
        if y1 > lm.shape[0] or x1 > lm.shape[1]:
            return False, 0.0
        patch = lm[y0:y1, x0:x1]
        c_ratio = (float(patch[fg].mean()) - float(patch[bg].mean())) / ref_contrast
        p_zm = patch.astype(np.float32) - float(patch.mean())
        ncc = float((p_zm * ref_zm).sum() / ((float(np.linalg.norm(p_zm)) + 1e-6) * ref_norm))
        if strong:
            return (c_ratio >= 0.30 and ncc >= 0.60), ncc
        return ((c_ratio >= 0.22 and ncc >= 0.52) or (c_ratio >= 0.38 and ncc >= 0.42)), ncc

    snapped = 0
    for idx, s in enumerate(merged):
        tpl = templates.get(idx)
        if tpl is None:
            continue
        prev_end = merged[idx - 1].end if idx else -1
        next_start = merged[idx + 1].start if idx + 1 < len(merged) else len(times)
        lo_s = max(prev_end + 1, s.start - window)
        hi_s = min(s.end, s.start + window)
        lo_e = max(s.start, s.end - window)
        hi_e = min(next_start - 1, s.end + window)

        old_s, old_e = s.start, s.end
        # Search for a solid anchor near the start so we can both expand fades and trim empty frames.
        anchor_s = None
        for cand in range(hi_s, max(lo_s - 1, s.start - 1), -1):
            ok, _ = is_present(cand, tpl)
            if ok:
                anchor_s = cand
                break
        if anchor_s is not None:
            new_s = anchor_s
            f = anchor_s - 1
            while f >= lo_s:
                ok, _ = is_present(f, tpl)
                if ok:
                    new_s = f
                    f -= 1
                elif f - 1 >= lo_s and is_present(f - 1, tpl, strong=True)[0]:
                    new_s = f - 1
                    f -= 2
                else:
                    break
            s.start = new_s
            s.t_start = float(times[new_s])

        anchor_e = None
        for cand in range(max(s.start, lo_e), min(hi_e, s.end + 1) + 1):
            ok, _ = is_present(cand, tpl)
            if ok:
                anchor_e = cand
                break
        if anchor_e is not None:
            new_e = anchor_e
            f = anchor_e + 1
            while f <= hi_e:
                ok, _ = is_present(f, tpl)
                if ok:
                    new_e = f
                    f += 1
                elif f + 1 <= hi_e and is_present(f + 1, tpl, strong=True)[0]:
                    new_e = f + 1
                    f += 2
                else:
                    break
            if new_e >= s.start:
                s.end = new_e
                s.t_end = float(times[new_e + 1]) if new_e + 1 < len(times) else float(times[new_e]) + 1.0 / fps

        if s.start != old_s or s.end != old_e:
            snapped += 1
            s.notes.append(f"snap({s.start - old_s:+d},{s.end - old_e:+d})")
    return snapped


def _make_stroke_tpl(ref_bgr: np.ndarray, bbox: tuple[int, int, int, int]):
    if ref_bgr is None or ref_bgr.size == 0:
        return None
    rh, rw = ref_bgr.shape[:2]
    x0 = max(0, min(rw - 1, int(bbox[0])))
    y0 = max(0, min(rh - 1, int(bbox[1])))
    x1 = max(x0 + 1, min(rw, int(bbox[2])))
    y1 = max(y0 + 1, min(rh, int(bbox[3])))
    if (x1 - x0) < 6 or (y1 - y0) < 6:
        return None
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    p85 = max(140.0, float(np.percentile(ref_gray, 85)))
    fg = ref_gray >= p85
    if int(fg.sum()) < 10:
        return None
    kernel = np.ones((5, 5), np.uint8)
    bg = cv2.dilate(fg.astype(np.uint8), kernel).astype(bool) & (~fg)
    if not bg.any():
        return None
    ref_contrast = float(ref_gray[fg].mean() - ref_gray[bg].mean())
    if ref_contrast < 16.0:
        return None
    return (x0, y0, x1, y1, fg, bg, ref_contrast)


def _stroke_contrast_ratio(crop: np.ndarray, tpl) -> float:
    if tpl is None or crop is None or crop.size == 0:
        return 0.0
    x0, y0, x1, y1, fg, bg, ref_contrast = tpl
    if y1 > crop.shape[0] or x1 > crop.shape[1]:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1] if crop.ndim == 3 else crop[y0:y1, x0:x1]
    return float((float(gray[fg].mean()) - float(gray[bg].mean())) / ref_contrast)


def _fold_norm(t: str) -> str:
    from qiroocr.extraction.postprocess import fold
    return fold(norm(t))


def _cons_key(t: str, require_cjk: bool) -> str:
    """Consensus voting key: normalized for CJK; exact with accents and punctuation for Latin scripts."""
    if require_cjk:
        return _fold_norm(t)
    return re.sub(r"\s+", " ", (t or "").strip())


def _bnd_text_match(rec_txt: str, rec_conf: float, expected: str) -> tuple[bool, bool]:
    """Return (confident_match, partial_match_candidate_for_QiroJudge)."""
    nt, ne = _fold_norm(rec_txt), _fold_norm(expected)
    if not nt or not ne:
        return False, False
    if nt == ne and rec_conf >= 0.55:
        return True, False
    sim = similarity(nt, ne)
    if sim >= 0.72 and rec_conf >= 0.60:
        return True, False
    if len(nt) >= 2 and (nt in ne or ne in nt) and rec_conf >= 0.72:
        return True, False
    if len(ne) <= 3 and sim >= 0.50 and rec_conf >= 0.68:
        return False, True
    return False, False


def pinpoint_exact_boundaries(
    merged: list[Segment],
    video: str,
    rect,
    times,
    fps: float,
    ocr: FastKeyframeOcr,
    oj,
    window: int = 20,
    activity=None,
    grabber: IndexedFrameGrabber | None = None,
) -> int:
    """Batched frame-exact adjustment (direct ROI OCR + QiroJudge/contrast) sharing RoiCache."""
    if not merged or len(times) == 0:
        return 0
    n_times = len(times)
    orig = [(s.start, s.end) for s in merged]
    tpls = {idx: _make_stroke_tpl(s.crops.get(s.best), s.bbox) for idx, s in enumerate(merged)}
    eval_cache: dict[tuple[int, int], bool] = {}

    own_grabber = grabber is None
    active_grabber = IndexedFrameGrabber(video, rect, times) if own_grabber else grabber
    try:
        if own_grabber:
            active_grabber.__enter__()

        def eval_batch(pairs: list[tuple[int, int]], preload_indices: set[int] | None = None) -> None:
            todo = [(i, f) for i, f in pairs if (i, f) not in eval_cache and 0 <= f < n_times]
            if not todo:
                return
            needed_f = [f for idx, f in todo if merged[idx].crops.get(f) is None]
            grabbed = active_grabber.get_many(needed_f, preload_indices=preload_indices) if needed_f else {}
            single_items: list[tuple[int, int, np.ndarray, tuple]] = []
            multi_items: list[tuple[int, int, np.ndarray]] = []
            for idx, f in todo:
                s = merged[idx]
                crop = s.crops.get(f)
                if crop is None:
                    crop = grabbed.get(f)
                if crop is None:
                    eval_cache[(idx, f)] = False
                    continue
                if "\n" in s.text or (s.bbox[2] - s.bbox[0]) < 8 or (s.bbox[3] - s.bbox[1]) < 8:
                    multi_items.append((idx, f, crop))
                else:
                    single_items.append((idx, f, crop, s.bbox))

            ambiguous: list[tuple[int, int, np.ndarray, tuple, bool]] = []
            if single_items:
                roi_res = ocr.read_roi_texts([(crop, bb) for _, _, crop, bb in single_items])
                for (idx, f, crop, bb), (txt, conf) in zip(single_items, roi_res):
                    s = merged[idx]
                    ok, soft = _bnd_text_match(txt, conf, s.text)
                    if ok:
                        eval_cache[(idx, f)] = True
                    else:
                        ambiguous.append((idx, f, crop, bb, soft))
            if multi_items:
                boxes_list = ocr.read_crops_with_boxes([crop for _, _, crop in multi_items])
                for (idx, f, crop), words in zip(multi_items, boxes_list):
                    s = merged[idx]
                    txt, conf, _, _ = join_boxes_to_text(words, shape=crop.shape, lang=ocr.lang, conf_thresh=0.65)
                    ok, soft = _bnd_text_match(txt, conf, s.text)
                    if ok:
                        eval_cache[(idx, f)] = True
                    else:
                        ambiguous.append((idx, f, crop, s.bbox, soft))
            if ambiguous:
                qj_todo = []
                for idx, f, crop, bb, soft in ambiguous:
                    cr = _stroke_contrast_ratio(crop, tpls.get(idx))
                    if soft or cr >= 0.22:
                        qj_todo.append((idx, f, tight(crop, bb), soft))
                    else:
                        eval_cache[(idx, f)] = False
                if qj_todo and hasattr(oj, "has_text_batch"):
                    preds = oj.has_text_batch([c for _, _, c, _ in qj_todo])
                    for (idx, f, _, soft), p in zip(qj_todo, preds):
                        thr = 0.72 if soft else 0.65
                        eval_cache[(idx, f)] = bool(p.kind == "dialogue" and p.has_text >= thr)
                else:
                    for idx, f, _, _ in qj_todo:
                        eval_cache[(idx, f)] = False

        # Round 1: check the 4 immediate boundary frames (skipping only clean boundaries already verified in crops).
        r1_pairs: list[tuple[int, int]] = []
        limits: dict[int, tuple[int, int]] = {}
        for idx, s in enumerate(merged):
            if float(getattr(s, "local_conf", 0.0)) >= 0.85 and (s.text or "").strip():
                eval_cache[(idx, s.best)] = True
            verified_set = getattr(s, "_verified_frames", None)
            if verified_set:
                for vf in verified_set:
                    if s.start <= vf <= s.end:
                        eval_cache[(idx, int(vf))] = True
            lo_lim = (orig[idx - 1][1] + 1) if idx > 0 else 0
            hi_lim = (orig[idx + 1][0] - 1) if idx + 1 < len(merged) else (n_times - 1)
            limits[idx] = (lo_lim, hi_lim)
            if activity is not None and s.start in s.crops and s.start > lo_lim and int(activity[s.start - 1]) == 0 and int(activity[s.start]) >= 25:
                r1_pairs.append((idx, s.start))
            else:
                if s.start - 1 >= lo_lim:
                    r1_pairs.append((idx, s.start - 1))
                r1_pairs.append((idx, s.start))
            if activity is not None and s.end in s.crops and s.end < hi_lim and int(activity[s.end + 1]) == 0 and int(activity[s.end]) >= 25:
                r1_pairs.append((idx, s.end))
            else:
                r1_pairs.append((idx, s.end))
                if s.end + 1 <= hi_lim:
                    r1_pairs.append((idx, s.end + 1))
        eval_batch(r1_pairs)

        # Mark skipped activity==0 boundaries as False only if s.start / s.end returned True.
        if activity is not None:
            for idx, s in enumerate(merged):
                lo_lim, hi_lim = limits[idx]
                if s.start > lo_lim and (idx, s.start - 1) not in eval_cache and eval_cache.get((idx, s.start), False) and int(activity[s.start - 1]) == 0:
                    eval_cache[(idx, s.start - 1)] = False
                if s.end < hi_lim and (idx, s.end + 1) not in eval_cache and eval_cache.get((idx, s.end), False) and int(activity[s.end + 1]) == 0:
                    eval_cache[(idx, s.end + 1)] = False

        tasks: list[list] = []
        best_check: list[tuple[int, int]] = []
        for idx, s in enumerate(merged):
            if not eval_cache.get((idx, s.start), False) or not eval_cache.get((idx, s.end), False):
                best_check.append((idx, s.best))
        if best_check:
            eval_batch(best_check)

        for idx, s in enumerate(merged):
            lo_lim, hi_lim = limits[idx]
            m_s = eval_cache.get((idx, s.start), False)
            m_prev = eval_cache.get((idx, s.start - 1), False) if s.start > lo_lim else False
            if m_s and not m_prev:
                pass
            elif m_prev:
                lo = max(lo_lim, s.start - window)
                hi = s.start - 1
                tasks.append([idx, "start", "first_true", lo, hi])
            elif not m_s:
                anchor = s.best if (s.start <= s.best <= s.end and eval_cache.get((idx, s.best), False)) else s.end
                if eval_cache.get((idx, anchor), False) and s.start < anchor:
                    tasks.append([idx, "start", "first_true", s.start + 1, anchor])
            m_e = eval_cache.get((idx, s.end), False)
            m_next = eval_cache.get((idx, s.end + 1), False) if s.end < hi_lim else False
            if m_e and not m_next:
                pass
            elif m_next:
                lo = s.end + 1
                hi = min(hi_lim, s.end + window)
                tasks.append([idx, "end", "last_true", lo, hi])
            elif not m_e:
                anchor = s.best if (s.start <= s.best <= s.end and eval_cache.get((idx, s.best), False)) else s.start
                if eval_cache.get((idx, anchor), False) and anchor < s.end:
                    tasks.append([idx, "end", "last_true", anchor, s.end - 1])

        win_preload = {
            f for _idx, _side, _mode, lo, hi in tasks
            for f in range(lo, hi + 1)
        }
        for round_idx in range(7):
            active = [t for t in tasks if t[3] < t[4]]
            if not active:
                break
            probes = []
            for idx, _side, mode, lo, hi in active:
                mid = (lo + hi) // 2 if mode == "first_true" else (lo + hi + 1) // 2
                probes.append((idx, mid))
            eval_batch(probes, preload_indices=win_preload if round_idx == 0 else None)
            for t in active:
                idx, _side, mode, lo, hi = t
                mid = (lo + hi) // 2 if mode == "first_true" else (lo + hi + 1) // 2
                ok = eval_cache.get((idx, mid), False)
                if mode == "first_true":
                    if ok:
                        t[4] = mid
                    else:
                        t[3] = mid + 1
                else:
                    if ok:
                        t[3] = mid
                    else:
                        t[4] = mid - 1
    finally:
        if own_grabber:
            active_grabber.__exit__(None, None, None)

    new_starts = {idx: s.start for idx, s in enumerate(merged)}
    new_ends = {idx: s.end for idx, s in enumerate(merged)}
    for idx, side, mode, lo, hi in tasks:
        pos = hi if mode == "first_true" else lo
        if eval_cache.get((idx, pos), False):
            if side == "start":
                new_starts[idx] = pos
            else:
                new_ends[idx] = pos

    snapped = 0
    for idx, s in enumerate(merged):
        ns = new_starts[idx]
        ne = new_ends[idx]
        if idx > 0 and ns <= merged[idx - 1].end:
            ns = merged[idx - 1].end + 1
        if ns <= ne:
            if ns != s.start or ne != s.end:
                s.notes.append(f"pin({ns - s.start:+d},{ne - s.end:+d})")
                snapped += 1
            s.start = ns
            s.end = ne
            s.t_start = float(times[ns])
            s.t_end = float(times[ne + 1]) if ne + 1 < n_times else float(times[ne]) + 1.0 / fps
    return snapped


def _qiro_hybrid_bisect(seg: Segment, ocr: FastKeyframeOcr, overlay_model: dict,
                        video: str, rect, times, fps: float, activity=None,
                        pre_crops: dict[int, np.ndarray] | None = None,
                        eff_lang: str = "ch", max_depth: int = 6) -> list[Segment]:
    """Monotonic splitter for long/mixed blocks: samples anchors every 6f + dips and bisects each transition."""
    idx = list(range(seg.start, seg.end + 1))
    if pre_crops is not None and all(pre_crops.get(f) is not None for f in idx):
        crops = {f: pre_crops[f] for f in idx}
    else:
        crops = grab_frame_indices(video, rect, times, idx)
        if any(crops.get(f) is None for f in idx):
            return [seg]

    cache: dict[int, tuple[str, float, list[dict], tuple[int, int, int, int]]] = {}

    def read_many(frame_list: list[int]) -> None:
        todo = [f for f in frame_list if f not in cache]
        if not todo:
            return
        words_batch = ocr.read_crops_with_boxes([crops[f] for f in todo])
        for f, words in zip(todo, words_batch):
            clean_w = filter_frame_boxes(words, overlay_model)
            cache[f] = join_boxes_to_text(clean_w, shape=crops[f].shape, lang=eff_lang, conf_thresh=0.72)

    def read_at(frame_idx: int):
        if frame_idx not in cache:
            read_many([frame_idx])
        return cache[frame_idx]

    def same_reading(ra, rb) -> bool:
        ta, tb = ra[0], rb[0]
        na, nb = norm(ta), norm(tb)
        if not na and not nb:
            return True
        if not na or not nb:
            return False
        return similarity(ta, tb) >= 0.78 or na in nb or nb in na

    out_parts: list[tuple[int, int, str, float, list[dict], tuple[int, int, int, int]]] = []

    if (seg.end - seg.start) > 12:
        anchor_set = set(range(seg.start, seg.end + 1, 6))
        anchor_set.add(seg.end)
        if activity is not None and seg.peak > 0:
            thr_dip = max(10, int(0.35 * seg.peak))
            for f in range(seg.start + 1, seg.end):
                if activity[f] < thr_dip and activity[f] <= activity[f - 1] and activity[f] <= activity[f + 1]:
                    anchor_set.add(f)
        anchors = sorted(anchor_set)
        read_many(anchors)
        boundaries: list[int] = [seg.start]
        for a, b in zip(anchors, anchors[1:]):
            ra, rb = cache[a], cache[b]
            if same_reading(ra, rb):
                continue
            lo, hi = a, b
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if same_reading(ra, read_at(mid)):
                    lo = mid
                else:
                    hi = mid
            if hi > boundaries[-1]:
                boundaries.append(hi)
        spans = []
        for s_pos, bnd in enumerate(boundaries):
            en_pos = (boundaries[s_pos + 1] - 1) if s_pos + 1 < len(boundaries) else seg.end
            if en_pos >= bnd:
                spans.append((bnd, en_pos))
        # Merge contiguous spans with the same text; never jump over empty gaps.
        merged_spans: list[tuple[int, int, str, float, list[dict], tuple[int, int, int, int]]] = []
        for st, en in spans:
            mid = (st + en) // 2
            rm = read_at(mid)
            if not norm(rm[0]):
                ra, rb = read_at(st), read_at(en)
                rm = rb if len(norm(rb[0])) >= len(norm(ra[0])) else ra
            if not norm(rm[0]):
                continue
            if merged_spans and (st - merged_spans[-1][1]) <= 1 and same_reading(
                (merged_spans[-1][2], merged_spans[-1][3], merged_spans[-1][4], merged_spans[-1][5]),
                rm,
            ):
                prev = merged_spans[-1]
                best_r = rm if len(norm(rm[0])) > len(norm(prev[2])) else (prev[2], prev[3], prev[4], prev[5])
                merged_spans[-1] = (prev[0], en, best_r[0], best_r[1], best_r[2], best_r[3])
            else:
                merged_spans.append((st, en, rm[0], rm[1], rm[2], rm[3]))
        out_parts = merged_spans
    else:
        def split_span(a: int, b: int, depth: int) -> None:
            ra, rb = read_at(a), read_at(b)
            if (b - a) < 3 or depth >= max_depth or same_reading(ra, rb):
                mid = (a + b) // 2
                rm = read_at(mid)
                best_r = rm if (norm(rm[0]) and (not norm(rb[0]) or len(norm(rm[0])) >= len(norm(rb[0])))) else (rb if norm(rb[0]) else ra)
                if norm(best_r[0]):
                    out_parts.append((a, b, best_r[0], best_r[1], best_r[2], best_r[3]))
                return
            lo, hi = a, b
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if same_reading(ra, read_at(mid)):
                    lo = mid
                else:
                    hi = mid
            cut = hi
            if (cut - a) < 1 or (b - cut + 1) < 1:
                mid = (a + b) // 2
                rm = read_at(mid)
                best_r = rm if norm(rm[0]) else (rb if norm(rb[0]) else ra)
                if norm(best_r[0]):
                    out_parts.append((a, b, best_r[0], best_r[1], best_r[2], best_r[3]))
                return
            split_span(a, cut - 1, depth + 1)
            split_span(cut, b, depth + 1)
        split_span(seg.start, seg.end, 0)

    if len(out_parts) <= 1:
        if not out_parts:
            seg.text = ""
            return []
        st, en, txt, conf, lmeta, bbox = out_parts[0]
        if txt:
            seg.start, seg.end = st, en
            seg.t_start = float(times[st])
            seg.t_end = float(times[en + 1]) if en + 1 < len(times) else float(times[en]) + 1.0 / fps
            seg.text = txt
            setattr(seg, "local_conf", conf)
            seg.lines = lmeta
            seg.bbox = bbox
            best_f, keep_c = _resolve_span_best_crops(st, en, crops, seg.crops)
            if best_f != seg.best:
                setattr(seg, "_bisected_best", True)
            seg.best = best_f
            seg.crops.update(keep_c)
        return [seg]

    pieces: list[Segment] = []
    for st, en, txt, conf, lmeta, bbox in out_parts:
        best_f, keep_c = _resolve_span_best_crops(st, en, crops, seg.crops)
        part = Segment(
            st, en, float(times[st]),
            float(times[en + 1]) if en + 1 < len(times) else float(times[en]) + 1.0 / fps,
            peak=seg.peak, best=best_f, crops=keep_c,
            has_text=seg.has_text, text=txt, notes=list(seg.notes) + ["local_split"],
        )
        part.lines = lmeta
        part.bbox = bbox
        setattr(part, "local_conf", conf)
        setattr(part, "_bisected_best", True)
        pieces.append(part)
    return pieces


def _resolve_span_best_crops(
    st: int,
    en: int,
    pool: dict[int, np.ndarray],
    fallback: dict[int, np.ndarray] | None = None,
) -> tuple[int, dict[int, np.ndarray]]:
    """Choose a ``best`` frame inside ``[st, en]`` with an available crop and build ``crops``."""
    mid = (st + en) // 2
    keep_c: dict[int, np.ndarray] = {}
    for kf in (st, mid, en):
        img = pool.get(kf)
        if img is None and fallback is not None:
            img = fallback.get(kf)
        if img is not None:
            keep_c[int(kf)] = img

    if mid in keep_c:
        return mid, keep_c

    in_span = [
        int(f)
        for src in (pool, fallback or {})
        for f, img in src.items()
        if st <= int(f) <= en and img is not None
    ]
    candidates = in_span or [
        int(f)
        for src in (pool, fallback or {})
        for f, img in src.items()
        if img is not None
    ]
    if not candidates:
        return mid, keep_c

    best_f = min(candidates, key=lambda f: abs(f - mid))
    img = pool.get(best_f)
    if img is None and fallback is not None:
        img = fallback.get(best_f)
    if img is not None:
        keep_c[best_f] = img
    return best_f, keep_c


def _seg_best_crop(s: Segment) -> np.ndarray:
    """Return the crop for ``s.best``, or the closest saved frame if ``s.best`` is missing."""
    if s.best in s.crops:
        return s.crops[s.best]
    if not s.crops:
        raise KeyError(s.best)
    nearest = min(s.crops, key=lambda f: abs(int(f) - int(s.best)))
    s.best = int(nearest)
    return s.crops[nearest]


def _bisect_same_reading(ra, rb) -> bool:
    """Compare two local readings while bisecting a long block."""
    ta, tb = ra[0], rb[0]
    na, nb = norm(ta), norm(tb)
    if not na and not nb:
        return True
    if not na or not nb:
        return False
    return similarity(ta, tb) >= 0.78 or na in nb or nb in na


def _batch_bisect_segments(
    candidates: list[Segment],
    bisect_indices: list[int],
    ocr: FastKeyframeOcr,
    overlay_model: dict,
    grabber: IndexedFrameGrabber,
    times,
    fps: float,
    *,
    activity=None,
    eff_lang: str = "ch",
    seed_ocr: dict[int, tuple[str, float, list[dict], tuple[int, int, int, int]]] | None = None,
) -> dict[int, list[Segment]]:
    """Bisect all long and short segments in batched waves without 1-by-1 OCR calls."""
    if not bisect_indices:
        return {}

    long_idx = [i for i in bisect_indices if (candidates[i].end - candidates[i].start) > 12]
    short_idx = [i for i in bisect_indices if (candidates[i].end - candidates[i].start) <= 12]

    frame_ocr: dict[int, tuple[str, float, list[dict], tuple[int, int, int, int]]] = dict(seed_ocr or {})
    known_crops: dict[int, np.ndarray] = {}
    for seg_idx in bisect_indices:
        for kf, kc in candidates[seg_idx].crops.items():
            if kc is not None:
                known_crops[int(kf)] = kc

    def ensure_ocr(frame_ids: list[int], preload: set[int] | None = None) -> None:
        todo = sorted({int(f) for f in frame_ids if int(f) not in frame_ocr})
        if not todo:
            return
        need_grab = [f for f in todo if f not in known_crops]
        if need_grab:
            grabbed = grabber.get_many(need_grab, preload_indices=preload)
            for gf, gc in grabbed.items():
                if gc is not None:
                    known_crops[int(gf)] = gc
        valid_f = [f for f in todo if known_crops.get(f) is not None]
        if valid_f:
            words_batch = ocr.read_crops_with_boxes([known_crops[f] for f in valid_f])
            for f, words in zip(valid_f, words_batch):
                clean_w = filter_frame_boxes(words, overlay_model)
                frame_ocr[f] = join_boxes_to_text(clean_w, shape=known_crops[f].shape, lang=eff_lang, conf_thresh=0.72)
        for f in todo:
            frame_ocr.setdefault(f, ("", 0.0, [], (0, 0, 0, 0)))

    def materialize_seg(seg: Segment, out_parts: list[tuple]) -> list[Segment]:
        if len(out_parts) <= 1:
            if not out_parts:
                seg.text = ""
                return []
            st, en, txt, conf, lmeta, bbox = out_parts[0]
            if txt:
                seg.start, seg.end = st, en
                seg.t_start = float(times[st])
                seg.t_end = float(times[en + 1]) if en + 1 < len(times) else float(times[en]) + 1.0 / fps
                seg.text = txt
                setattr(seg, "local_conf", conf)
                seg.lines = lmeta
                seg.bbox = bbox
                best_f, keep_c = _resolve_span_best_crops(st, en, known_crops, seg.crops)
                if best_f != seg.best:
                    setattr(seg, "_bisected_best", True)
                seg.best = best_f
                seg.crops.update(keep_c)
            return [seg]
        pieces: list[Segment] = []
        for st, en, txt, conf, lmeta, bbox in out_parts:
            best_f, keep_c = _resolve_span_best_crops(st, en, known_crops, seg.crops)
            part = Segment(
                st, en, float(times[st]),
                float(times[en + 1]) if en + 1 < len(times) else float(times[en]) + 1.0 / fps,
                peak=seg.peak, best=best_f, crops=keep_c,
                has_text=seg.has_text, text=txt, notes=list(seg.notes) + ["local_split"],
            )
            part.lines = lmeta
            part.bbox = bbox
            setattr(part, "local_conf", conf)
            setattr(part, "_bisected_best", True)
            pieces.append(part)
        return pieces

    out_map: dict[int, list[Segment]] = {}

    if long_idx:
        anchors_by_seg: dict[int, list[int]] = {}
        all_anchors: list[int] = []
        all_long_frames: set[int] = set()
        for seg_idx in long_idx:
            seg = candidates[seg_idx]
            all_long_frames.update(range(seg.start, seg.end + 1))
            aset = set(range(seg.start, seg.end + 1, 6))
            aset.add(seg.end)
            if activity is not None and seg.peak > 0:
                thr_dip = max(10, int(0.35 * seg.peak))
                for f in range(seg.start + 1, seg.end):
                    if activity[f] < thr_dip and activity[f] <= activity[f - 1] and activity[f] <= activity[f + 1]:
                        aset.add(f)
            anc = sorted(aset)
            anchors_by_seg[seg_idx] = anc
            all_anchors.extend(anc)

        ensure_ocr(all_anchors, preload=all_long_frames)

        # Binary search wave for each pair of differing anchors.
        pair_tasks: dict[int, list[list[int]]] = {}
        active_tasks: list[list[int]] = []
        for seg_idx in long_idx:
            anc = anchors_by_seg[seg_idx]
            seg_tasks: list[list[int]] = []
            for a, b in zip(anc, anc[1:]):
                if not _bisect_same_reading(frame_ocr[a], frame_ocr[b]):
                    t = [seg_idx, a, b, a, b]  # [seg_idx, orig_a, orig_b, lo, hi]
                    seg_tasks.append(t)
                    active_tasks.append(t)
            pair_tasks[seg_idx] = seg_tasks

        for _ in range(7):
            moving = [t for t in active_tasks if t[4] - t[3] > 1]
            if not moving:
                break
            ensure_ocr([(t[3] + t[4]) // 2 for t in moving])
            for t in moving:
                mid = (t[3] + t[4]) // 2
                if _bisect_same_reading(frame_ocr[t[1]], frame_ocr[mid]):
                    t[3] = mid
                else:
                    t[4] = mid

        # Assemble spans and batch-read missing midpoints / endpoints.
        spans_by_seg: dict[int, list[tuple[int, int]]] = {}
        mid_probes: list[int] = []
        for seg_idx in long_idx:
            seg = candidates[seg_idx]
            boundaries = [seg.start]
            for t in pair_tasks[seg_idx]:
                hi = t[4]
                if hi > boundaries[-1]:
                    boundaries.append(hi)
            spans = []
            for pos, bnd in enumerate(boundaries):
                en_pos = (boundaries[pos + 1] - 1) if pos + 1 < len(boundaries) else seg.end
                if en_pos >= bnd:
                    spans.append((bnd, en_pos))
                    mid_probes.append((bnd + en_pos) // 2)
            spans_by_seg[seg_idx] = spans
        ensure_ocr(mid_probes)

        edge_probes: list[int] = []
        for seg_idx in long_idx:
            for st, en in spans_by_seg[seg_idx]:
                if not norm(frame_ocr[(st + en) // 2][0]):
                    edge_probes.extend((st, en))
        ensure_ocr(edge_probes)

        for seg_idx in long_idx:
            seg = candidates[seg_idx]
            merged_spans: list[tuple[int, int, str, float, list[dict], tuple[int, int, int, int]]] = []
            for st, en in spans_by_seg[seg_idx]:
                rm = frame_ocr[(st + en) // 2]
                if not norm(rm[0]):
                    ra, rb = frame_ocr[st], frame_ocr[en]
                    rm = rb if len(norm(rb[0])) >= len(norm(ra[0])) else ra
                if not norm(rm[0]):
                    continue
                if merged_spans and (st - merged_spans[-1][1]) <= 1 and _bisect_same_reading(
                    (merged_spans[-1][2], merged_spans[-1][3], merged_spans[-1][4], merged_spans[-1][5]),
                    rm,
                ):
                    prev = merged_spans[-1]
                    best_r = rm if len(norm(rm[0])) > len(norm(prev[2])) else (prev[2], prev[3], prev[4], prev[5])
                    merged_spans[-1] = (prev[0], en, best_r[0], best_r[1], best_r[2], best_r[3])
                else:
                    merged_spans.append((st, en, rm[0], rm[1], rm[2], rm[3]))
            out_map[seg_idx] = materialize_seg(seg, merged_spans)

    if short_idx:
        short_frames = sorted({
            f for seg_idx in short_idx
            for f in range(candidates[seg_idx].start, candidates[seg_idx].end + 1)
        })
        missing_short = [f for f in short_frames if f not in known_crops]
        if missing_short:
            known_crops.update(grabber.get_many(missing_short))
        for seg_idx in short_idx:
            out_map[seg_idx] = _qiro_hybrid_bisect(
                candidates[seg_idx], ocr, overlay_model, grabber.video, grabber.rect, times, fps,
                activity=activity, pre_crops=known_crops, eff_lang=eff_lang,
            )
    return out_map


def _run_qiro_hybrid(segs: list[Segment], oj, *, ocr: FastKeyframeOcr, video: str, rect,
                     times, masks, fps: float, lens_read, has_workers: bool,
                     opt: Options, stages: dict, log=None, activity=None,
                     eff_lang: str = "ch", eff_require_cjk: bool = True,
                     grabber: IndexedFrameGrabber | None = None) -> list[Segment]:
    own_grabber = grabber is None
    active_grabber = IndexedFrameGrabber(video, rect, times) if own_grabber else grabber
    try:
        if own_grabber:
            active_grabber.__enter__()
        return _run_qiro_hybrid_body(
            segs, oj, ocr=ocr, video=video, rect=rect, times=times, masks=masks, fps=fps,
            lens_read=lens_read, has_workers=has_workers, opt=opt, stages=stages, log=log,
            activity=activity, eff_lang=eff_lang, eff_require_cjk=eff_require_cjk,
            active_grabber=active_grabber,
        )
    finally:
        if own_grabber:
            active_grabber.__exit__(None, None, None)


def _run_qiro_hybrid_body(segs: list[Segment], oj, *, ocr: FastKeyframeOcr, video: str, rect,
                          times, masks, fps: float, lens_read, has_workers: bool,
                          opt: Options, stages: dict, log=None, activity=None,
                          eff_lang: str = "ch", eff_require_cjk: bool = True,
                          active_grabber: IndexedFrameGrabber) -> list[Segment]:
    """QiroFast V2 flow: QiroJudge V2 + local PP-OCRv5 on keyframes + consensus + selective Lens."""
    from qiroocr.validation.noise import _PROMO_NOISE_RE

    t = time.perf_counter()
    if not segs:
        stages["presencia_s"] = 0.0
        stages["decisor_presencia_s"] = 0.0
        stages["lens_s"] = 0.0
        return []

    # 3a. Ultra-fast QiroJudge V2 pre-filter over full zone crops (~0.3s on CPU).
    preds = oj.has_text_batch([s.crops[s.best] for s in segs])
    candidates: list[Segment] = []
    for s, p in zip(segs, preds):
        s.has_text = float(p.has_text)
        setattr(s, "_qj_kind", str(p.kind))
        dur = s.end - s.start + 1
        if p.kind == "empty" and p.has_text < 0.22 and dur <= 4:
            continue
        candidates.append(s)
    stages["presencia_s"] = time.perf_counter() - t
    _log(log, f"[3/6] QiroJudge V2 ({len(candidates)}/{len(segs)} candidates) → local OCR ({ocr.provider}) …")

    # 3b. Batched local PP-OCRv5 OCR over each candidate's keyframes + static overlay cleanup.
    t_ocr = time.perf_counter()
    boxes_best = ocr.read_crops_with_boxes([s.crops[s.best] for s in candidates])
    overlay_model = clean_segment_boxes(candidates, boxes_best, fps, lang=eff_lang, conf_thresh=0.72)

    # 3c. Check [start, end] endpoints and confirmed dips: detect wipes and split real text changes.
    gh, gw = rect[3] // 4, rect[2] // 4
    check_indices: list[int] = []
    dip_probe_idx: list[tuple[int, int]] = []
    for i, s in enumerate(candidates):
        fr = sorted(s.crops)
        dur = s.end - s.start + 1
        if len(fr) < 2 or dur < 6:
            continue
        dip_f = None
        if activity is not None and dur >= 12 and s.peak > 0:
            sub_act = activity[s.start + 1:s.end]
            if len(sub_act):
                m_pos = int(np.argmin(sub_act))
                if int(sub_act[m_pos]) < max(10, int(0.30 * s.peak)):
                    dip_f = s.start + 1 + m_pos
        ma = np.unpackbits(masks[fr[0]])[:gh * gw].astype(bool)
        mb = np.unpackbits(masks[fr[-1]])[:gh * gw].astype(bool)
        miou = (ma & mb).sum() / max(1, (ma | mb).sum())
        if miou < 0.85 or dur >= 20 or not s.text or getattr(s, "local_conf", 0.0) < 0.94 or dip_f is not None:
            check_indices.append(i)
            if dip_f is not None:
                dip_probe_idx.append((i, dip_f))

    confirmed_dips: set[int] = set()
    if dip_probe_idx:
        dip_frames_map = active_grabber.get_many([f for _, f in dip_probe_idx])
        dip_rois = [(dip_frames_map.get(f), candidates[i].bbox) for i, f in dip_probe_idx]
        dip_res = ocr.read_roi_texts(dip_rois)
        for (seg_idx, _f), (d_txt, d_conf) in zip(dip_probe_idx, dip_res):
            if not _bnd_text_match(d_txt, d_conf, candidates[seg_idx].text)[0]:
                confirmed_dips.add(seg_idx)

    bisect_indices: list[int] = []
    seed_ocr: dict[int, tuple[str, float, list[dict], tuple[int, int, int, int]]] = {}
    if check_indices:
        # Fast ROI pass over endpoints of stable single-line segments: avoids DBNet det on CPU/GPU.
        roi_fast_pairs: list[tuple[int, np.ndarray, tuple]] = []
        roi_fast_segs: list[int] = []
        det_check_indices: list[int] = []
        for seg_idx in check_indices:
            s = candidates[seg_idx]
            bb = getattr(s, "bbox", (0, 0, 0, 0))
            if (
                s.text
                and "\n" not in s.text
                and float(getattr(s, "local_conf", 0.0)) >= 0.88
                and (bb[2] - bb[0]) >= 8
                and (bb[3] - bb[1]) >= 8
                and seg_idx not in confirmed_dips
            ):
                fr = sorted(s.crops)
                c_first, c_last = s.crops[fr[0]], s.crops[fr[-1]]
                sh, sw = c_first.shape[:2]
                pad_bb = (max(0, bb[0] - 32), max(0, bb[1] - 6), min(sw, bb[2] + 32), min(sh, bb[3] + 6))
                roi_fast_segs.append(seg_idx)
                roi_fast_pairs.append((seg_idx, c_first, pad_bb))
                roi_fast_pairs.append((seg_idx, c_last, pad_bb))
            else:
                det_check_indices.append(seg_idx)

        if roi_fast_pairs:
            roi_fast_res = ocr.read_roi_texts([(im, pb) for _, im, pb in roi_fast_pairs])
            for pos, seg_idx in enumerate(roi_fast_segs):
                s = candidates[seg_idx]
                ta_r, ca_r = roi_fast_res[2 * pos]
                tb_r, cb_r = roi_fast_res[2 * pos + 1]
                k_cur = _cons_key(s.text, eff_require_cjk)
                if (
                    ca_r >= 0.90
                    and cb_r >= 0.90
                    and _cons_key(ta_r, eff_require_cjk) == k_cur
                    and _cons_key(tb_r, eff_require_cjk) == k_cur
                ):
                    cur_conf = float(getattr(s, "local_conf", 0.0))
                    if (
                        ta_r == tb_r
                        and ta_r != s.text
                        and min(ca_r, cb_r) >= 0.96
                        and cur_conf < min(ca_r, cb_r) - 0.01
                    ):
                        s.text = ta_r
                        setattr(s, "local_conf", max(ca_r, cb_r))
                        s.notes.append("roi_clean")
                    fr = sorted(s.crops)
                    seed_ocr[int(fr[0])] = (ta_r, ca_r, getattr(s, "lines", []), s.bbox)
                    seed_ocr[int(fr[-1])] = (tb_r, cb_r, getattr(s, "lines", []), s.bbox)
                    vf = getattr(s, "_verified_frames", None)
                    if vf is None:
                        vf = set()
                        setattr(s, "_verified_frames", vf)
                    vf.add(int(fr[0]))
                    vf.add(int(fr[-1]))
                else:
                    det_check_indices.append(seg_idx)

        end_crops = []
        for seg_idx in det_check_indices:
            s = candidates[seg_idx]
            fr = sorted(s.crops)
            end_crops.append(s.crops[fr[0]])
            end_crops.append(s.crops[fr[-1]])
        end_boxes = ocr.read_crops_with_boxes(end_crops) if end_crops else []
        for pos, seg_idx in enumerate(det_check_indices):
            s = candidates[seg_idx]
            dur = s.end - s.start + 1
            fr = sorted(s.crops)
            c_first, c_last = s.crops[fr[0]], s.crops[fr[-1]]
            w_a = filter_frame_boxes(end_boxes[2 * pos], overlay_model)
            w_b = filter_frame_boxes(end_boxes[2 * pos + 1], overlay_model)
            t_a, conf_a, lines_a, bbox_a = join_boxes_to_text(w_a, shape=c_first.shape, lang=eff_lang, conf_thresh=0.72)
            t_b, conf_b, lines_b, bbox_b = join_boxes_to_text(w_b, shape=c_last.shape, lang=eff_lang, conf_thresh=0.72)
            seed_ocr[int(fr[0])] = (t_a, conf_a, lines_a, bbox_a)
            seed_ocr[int(fr[-1])] = (t_b, conf_b, lines_b, bbox_b)
            na, nb, n_cur = norm(t_a), norm(t_b), norm(s.text)

            if na and nb and n_cur:
                same_bn = _fold_norm(t_b) == _fold_norm(s.text)
                same_an = _fold_norm(t_a) == _fold_norm(s.text)
                if not same_an and n_cur in nb and na in nb and len(nb) > len(n_cur) and conf_b >= 0.85:
                    s.text, s.lines, s.bbox = t_b, lines_b, bbox_b
                    setattr(s, "local_conf", conf_b)
                    s.notes.append("wipe_upgrade")
                    continue
                if not same_bn and n_cur in na and nb in na and len(na) > len(n_cur) and conf_a >= 0.85:
                    s.text, s.lines, s.bbox = t_a, lines_a, bbox_a
                    setattr(s, "local_conf", conf_a)
                    s.notes.append("wipe_upgrade")
                    continue

            if opt.split_changes:
                if not n_cur and (na or nb or s.has_text >= 0.35 or dur >= 16):
                    bisect_indices.append(seg_idx)
                elif dur >= 16 and (not na or not nb):
                    bisect_indices.append(seg_idx)
                elif na and nb and similarity(_fold_norm(t_a), _fold_norm(t_b)) < 0.78 and _fold_norm(t_a) not in _fold_norm(t_b) and _fold_norm(t_b) not in _fold_norm(t_a):
                    bisect_indices.append(seg_idx)
                elif seg_idx in confirmed_dips:
                    bisect_indices.append(seg_idx)

    if bisect_indices:
        split_needed = _batch_bisect_segments(
            candidates, bisect_indices, ocr, overlay_model, active_grabber, times, fps,
            activity=activity, eff_lang=eff_lang, seed_ocr=seed_ocr,
        )
        rebuilt: list[Segment] = []
        for idx, s in enumerate(candidates):
            if idx in split_needed:
                rebuilt.extend(split_needed[idx])
            else:
                rebuilt.append(s)
        candidates = rebuilt

    # 3d. Multi-frame consensus over internal crops (prefers majority full reading).
    if not eff_require_cjk:
        extra_lat_idx: list[tuple[int, int]] = []
        for i, s in enumerate(candidates):
            if not _has_valid_text(s.text, False):
                continue
            dur = s.end - s.start + 1
            if dur >= 3 and len(s.crops) < 3:
                for pf in (s.start + dur // 3, (s.start + s.end) // 2, s.start + (2 * dur) // 3):
                    if s.start <= pf <= s.end and pf not in s.crops:
                        extra_lat_idx.append((i, pf))
        if extra_lat_idx:
            lat_map = active_grabber.get_many([f for _, f in extra_lat_idx])
            for seg_idx, pf in extra_lat_idx:
                im = lat_map.get(pf)
                if im is not None:
                    candidates[seg_idx].crops[pf] = im

    # 3d. Two-wave multi-frame consensus (saves ~45% ROI OCR when the 2nd frame already confirms majority).
    roi_cons_jobs: list[tuple[int, int, np.ndarray, tuple]] = []
    roi_second_candidates: dict[int, tuple[int, np.ndarray, tuple]] = {}
    for i, s in enumerate(candidates):
        if not _has_valid_text(s.text, eff_require_cjk):
            continue
        fr = sorted(s.crops)
        other = [f for f in fr if f != s.best and s.crops.get(f) is not None]
        if not other:
            continue
        cands_f = [other[len(other) // 4], other[(3 * len(other)) // 4]] if len(other) >= 3 else other
        cf0 = cands_f[0]
        im0 = s.crops[cf0]
        x0, y0, x1, y1 = s.bbox
        pad0 = (max(0, x0 - 32), y0, min(im0.shape[1], x1 + 32), y1)
        roi_cons_jobs.append((i, cf0, im0, pad0))
        if len(cands_f) >= 2:
            cf1 = cands_f[1]
            im1 = s.crops[cf1]
            pad1 = (max(0, x0 - 32), y0, min(im1.shape[1], x1 + 32), y1)
            roi_second_candidates[i] = (cf1, im1, pad1)
    if roi_cons_jobs:
        roi_cons_res = ocr.read_roi_texts([(im, pad_bb) for _, _, im, pad_bb in roi_cons_jobs])
        det_cons_segs: set[int] = set()
        roi_map: dict[tuple[int, int], tuple[str, float]] = {}
        wave2_jobs: list[tuple[int, int, np.ndarray, tuple]] = []
        for (seg_idx, cf, _im, _bb), (r_txt, r_conf) in zip(roi_cons_jobs, roi_cons_res):
            roi_map[(seg_idx, cf)] = (r_txt, r_conf)
            s = candidates[seg_idx]
            cur_conf = float(getattr(s, "local_conf", 0.0))
            if (
                cur_conf < 0.94
                or _cons_key(r_txt, eff_require_cjk) != _cons_key(s.text, eff_require_cjk)
                or r_conf < 0.90
                or (r_txt != s.text and r_conf > cur_conf + 0.02)
            ):
                det_cons_segs.add(seg_idx)
                sec = roi_second_candidates.get(seg_idx)
                if sec is not None:
                    wave2_jobs.append((seg_idx, sec[0], sec[1], sec[2]))
        if wave2_jobs:
            wave2_res = ocr.read_roi_texts([(im, pb) for _, _, im, pb in wave2_jobs])
            for job, res2 in zip(wave2_jobs, wave2_res):
                roi_cons_jobs.append(job)
                roi_map[(job[0], job[1])] = res2
        if det_cons_segs:
            by_seg: dict[int, list[tuple[str, float, list[dict], tuple, int]]] = {}
            need_det_jobs: list[tuple[int, int, np.ndarray, tuple]] = []
            for job in roi_cons_jobs:
                seg_idx, cf, _crop, _bb = job
                if seg_idx not in det_cons_segs:
                    continue
                s = candidates[seg_idx]
                r_txt, r_conf = roi_map[(seg_idx, cf)]
                if (
                    float(getattr(s, "local_conf", 0.0)) >= 0.94
                    and "\n" not in s.text
                    and _has_valid_text(r_txt, eff_require_cjk)
                    and r_conf >= 0.90
                    and similarity(_fold_norm(r_txt), _fold_norm(s.text)) >= 0.72
                ):
                    by_seg.setdefault(seg_idx, []).append((r_txt, r_conf, getattr(s, "lines", []), s.bbox, cf))
                else:
                    need_det_jobs.append(job)
            if need_det_jobs:
                c_boxes = ocr.read_crops_with_boxes([im for _, _, im, _ in need_det_jobs])
                for (seg_idx, cf, crop, _bb), words in zip(need_det_jobs, c_boxes):
                    cw = filter_frame_boxes(words, overlay_model)
                    txt, conf, lmeta, bb = join_boxes_to_text(cw, shape=crop.shape, lang=eff_lang, conf_thresh=0.72)
                    if _has_valid_text(txt, eff_require_cjk):
                        by_seg.setdefault(seg_idx, []).append((txt, conf, lmeta, bb, cf))
            for seg_idx, extra_reads in by_seg.items():
                s = candidates[seg_idx]
                cur_conf = float(getattr(s, "local_conf", 0.0))
                all_reads = [(s.text, cur_conf, getattr(s, "lines", []), s.bbox, s.best)] + extra_reads
                counts: dict[str, list[tuple[str, float, list[dict], tuple, int]]] = {}
                for r in all_reads:
                    counts.setdefault(_cons_key(r[0], eff_require_cjk), []).append(r)
                best_group = max(
                    counts.values(),
                    key=lambda grp: (len(grp), sum(x[1] for x in grp) / len(grp), len(norm(grp[0][0]))),
                )
                winner = max(
                    best_group,
                    key=lambda x: (sum(1 for z in best_group if z[0] == x[0]), x[1]),
                )
                key_changed = _cons_key(winner[0], eff_require_cjk) != _cons_key(s.text, eff_require_cjk)
                variant_better = (
                    winner[0] != s.text
                    and (
                        sum(1 for z in best_group if z[0] == winner[0])
                        > sum(1 for z in best_group if z[0] == s.text)
                        or winner[1] > cur_conf + 0.02
                    )
                )
                group_wins = (
                    (len(counts) == 1 and len(all_reads) >= 2 and variant_better)
                    or (
                        len(counts) > 1
                        and (
                            len(best_group) >= 2
                            or (len(counts) == len(all_reads) and max(x[1] for x in best_group) > cur_conf + 0.08)
                        )
                        and (key_changed or variant_better)
                    )
                )
                if group_wins:
                    s.notes.append("consensus_fix")
                    s.text = winner[0]
                    s.lines = winner[2]
                    s.bbox = winner[3]
                    setattr(s, "local_conf", winner[1])

    stages["ocr_local_s"] = time.perf_counter() - t_ocr
    stages["decisor_presencia_s"] = time.perf_counter() - t

    # 4. Selective Google Lens (optional / tolerant of failures or offline VPS).
    kept: list[Segment] = [s for s in candidates if _has_valid_text(s.text, eff_require_cjk)]

    t_lens = time.perf_counter()
    if has_workers and opt.lens_mode != "offline" and kept:
        if opt.lens_mode == "all":
            to_lens = [s for s in kept]
        else:
            to_lens = [
                s for s in kept
                if not s.text
                or getattr(s, "local_conf", 0.0) < 0.955
                or (eff_require_cjk and len(CJK.findall(s.text)) <= 2 and getattr(s, "local_conf", 0.0) < 0.97)
            ]
        if to_lens:
            _log(log, f"[4/6] Google Lens ({opt.lens_mode}): {len(to_lens)}/{len(kept)} uncertain lines …")
            backup = {
                id(s): (s.text, getattr(s, "local_conf", 0.0), getattr(s, "lines", []), s.bbox)
                for s in to_lens
            }
            try:
                lens_read(to_lens)
                for s in to_lens:
                    local_txt, local_conf, local_lines, local_bbox = backup[id(s)]
                    lens_txt = (s.text or "").strip()
                    if not lens_txt or _PROMO_NOISE_RE.search(re.sub(r"\s+", "", lens_txt)):
                        s.text = local_txt
                        s.lines = local_lines
                        s.bbox = local_bbox
                        continue
                    if not local_txt:
                        if not _has_valid_text(lens_txt, eff_require_cjk):
                            s.text = ""
                        else:
                            s.notes.append("lens_rescue")
                        continue
                    if norm(lens_txt) == norm(local_txt):
                        s.text = lens_txt
                        continue
                    compact_l = re.sub(r"\s+", "", lens_txt)
                    l_cjk = len(CJK.findall(lens_txt))
                    if eff_require_cjk and (l_cjk / max(1, len(compact_l))) < 0.55 and local_conf >= 0.85:
                        s.text = local_txt
                        s.lines = local_lines
                        s.bbox = local_bbox
                    elif local_conf < 0.88 and (not eff_require_cjk or l_cjk >= 2):
                        s.notes.append("lens_fix")
                    else:
                        picked, prob = oj.pick(tight(s.crops[s.best], local_bbox), [local_txt, lens_txt])
                        if norm(picked) != norm(lens_txt):
                            s.text = local_txt
                            s.lines = local_lines
                            s.bbox = local_bbox
                        else:
                            s.notes.append(f"lens_pick={prob:.2f}")
            except Exception as exc:
                _log(log, f"      WARNING: Google Lens unavailable ({type(exc).__name__}); using local reading")
                for s in to_lens:
                    local_txt, _c, local_lines, local_bbox = backup[id(s)]
                    s.text = local_txt
                    s.lines = local_lines
                    s.bbox = local_bbox
    stages["lens_s"] = time.perf_counter() - t_lens

    # 4b. Final visual check with QiroJudge over the tight text crop (rejects scene noise).
    if kept and hasattr(oj, "has_text_batch"):
        tight_crops = [tight(_seg_best_crop(s), s.bbox) for s in kept]
        tight_preds = oj.has_text_batch(tight_crops)
    else:
        tight_preds = [None] * len(kept)

    final_kept: list[Segment] = []
    for s, tp in zip(kept, tight_preds):
        if not _has_valid_text(s.text, eff_require_cjk):
            continue
        compact = re.sub(r"\s+", "", s.text)
        if _PROMO_NOISE_RE.search(compact):
            continue
        dur = s.end - s.start + 1
        cjk_n = len(CJK.findall(s.text))
        local_conf = float(getattr(s, "local_conf", 0.0))
        full_has_text = None if getattr(s, "_bisected_best", False) or "local_split" in s.notes else float(getattr(s, "has_text", 0.0))
        if tp is not None:
            s.has_text = max(float(s.has_text), float(tp.has_text)) if tp.kind == "dialogue" else float(tp.has_text)
            if _is_qirojudge_empty_noise(tp, compact, local_conf, dur, full_has_text=full_has_text):
                continue
        if dur <= 2 and eff_require_cjk and cjk_n == 0 and getattr(s, "has_text", 0.0) < 0.60:
            continue
        final_kept.append(s)
    return final_kept


def _is_qirojudge_empty_noise(
    tp, compact: str, local_conf: float, dur: int, *, full_has_text: float | None = None
) -> bool:
    """Return True if QiroJudge classifies the crop as empty or an isolated sign without dialogue."""
    n = len(compact)
    if full_has_text is not None and full_has_text >= 0.70 and local_conf >= 0.92:
        return False
    if full_has_text is not None and full_has_text < 0.04 and n == 1 and (tp is None or dur <= 16):
        return True
    if tp is None:
        return False
    probs = getattr(tp, "kind_probs", None)
    dlg_p = float(probs[0]) if probs and len(probs) >= 1 else (1.0 if tp.kind == "dialogue" else 0.0)
    if full_has_text is not None and full_has_text < 0.08 and n <= 2 and tp.kind != "dialogue" and dlg_p < 0.10:
        return True
    if tp.kind == "sign":
        fht = 0.0 if full_has_text is None else full_has_text
        if dur <= 5 and fht < 0.25 and float(getattr(tp, "kind_probability", 0.0)) >= 0.90 and dlg_p < 0.05 and n <= 2:
            return True
        return False
    if tp.kind != "empty":
        return False
    ht = float(tp.has_text)
    if ht < 0.12 and n == 1:
        return True
    if ht < 0.35 and (local_conf < 0.94 or n <= 3 or dur <= 3):
        return True
    if ht < 0.15 and (local_conf < 0.96 or n <= 2):
        return True
    return False


def _bbox_of(zone, fallback):
    import cv2 as _cv2
    from .segment import text_mask
    m = text_mask(_cv2.cvtColor(zone, _cv2.COLOR_BGR2GRAY))
    import numpy as _np
    ys, xs = _np.nonzero(m)
    if len(xs) < 20:
        return fallback
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def split_changes(segs, oj, video, rect, times, fps, same_min=0.5, max_splits=3, threads=1, masks=None, iou_skip=None,
                  pre_same=None):
    """Split consecutive lines that masks cannot distinguish (e.g., two short lines with similar layout).

    One query per segment: do the first and last crops show the same text? If not,
    decode the span and binary-search for the first differing frame. With ``masks`` and
    ``iou_skip``, sufficiently overlapping masks are treated as equal without querying
    (measured data showed this avoided ~88% of queries without errors).
    """
    out, n_split = [], 0
    gh, gw = rect[3] // 4, rect[2] // 4

    def first_check(seg):
        frames = sorted(seg.crops)
        if len(frames) < 2 or seg.end - seg.start < 6:
            return None
        if pre_same and id(seg) in pre_same:
            return pre_same[id(seg)]
        if masks is not None and iou_skip:
            ma = np.unpackbits(masks[frames[0]])[:gh * gw].astype(bool)
            mb = np.unpackbits(masks[frames[-1]])[:gh * gw].astype(bool)
            if (ma & mb).sum() / max(1, (ma | mb).sum()) >= iou_skip:
                return 1.0
        return oj.same_text(tight(seg.crops[frames[0]], seg.bbox), tight(seg.crops[frames[-1]], seg.bbox))

    with ThreadPoolExecutor(max(1, threads)) as pool:
        first = dict(zip(map(id, segs), pool.map(first_check, segs)))
    for seg in segs:
        queue, splits = [seg], 0
        while queue:
            cur = queue.pop(0)
            frames = sorted(cur.crops)
            if len(frames) < 2 or cur.end - cur.start < 6 or splits >= max_splits:
                out.append(cur)
                continue
            a, b = frames[0], frames[-1]
            same0 = first.get(id(cur))
            if same0 is None:
                same0 = oj.same_text(tight(cur.crops[a], cur.bbox), tight(cur.crops[b], cur.bbox))
            if same0 >= same_min:
                out.append(cur)
                continue
            idx = list(range(cur.start, cur.end + 1))
            grabbed = grab_frames(video, rect, times, [float(times[f]) for f in idx])
            crops = {f: grabbed.get(round(float(times[f]), 4)) for f in idx}
            if any(c is None for c in crops.values()):
                out.append(cur)
                continue
            ref = tight(crops[a] if a in crops else cur.crops[a], cur.bbox)
            lo, hi = max(a, cur.start), cur.end
            if oj.same_text(ref, tight(crops[hi], cur.bbox)) >= same_min:
                out.append(cur)
                continue
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if oj.same_text(ref, tight(crops[mid], cur.bbox)) >= same_min:
                    lo = mid
                else:
                    hi = mid
            cut = hi
            if cut - cur.start < 2 or cur.end - cut < 2:
                out.append(cur)
                continue
            parts = []
            for st, en in ((cur.start, cut - 1), (cut, cur.end)):
                mid = (st + en) // 2
                keep = {st + (en - st) // 4, mid, st + 3 * (en - st) // 4}
                part = Segment(st, en, float(times[st]),
                               float(times[en + 1]) if en + 1 < len(times) else float(times[en]) + 1 / fps,
                               peak=cur.peak, best=mid, crops={f: crops[f] for f in keep})
                part.bbox = _bbox_of(crops[mid], cur.bbox)
                part.has_text = cur.has_text
                part.notes = list(cur.notes) + ["split_change"]
                parts.append(part)
            out.append(parts[0])
            queue.append(parts[1])
            splits += 1
            n_split += 1
    return out, n_split


def clean_song_spans(events, song, fps, gap_s=3.0, min_alone_s=1.0):
    """Credit spans (ending): each slice keeps the line repeated in its neighbors
    (lyrics stay still while credits scroll), consecutive slices of the same verse are merged,
    and short credit-only slices are discarded."""
    if not song:
        return events
    inside = lambda s: any(a <= s.start <= b for a, b in song)
    out, block = [], []

    def flush():
        if not block:
            return
        lines = [[norm(x) for x in s.text.split("\n") if norm(x)] for s in block]
        raw = [[x for x in s.text.split("\n") if norm(x)] for s in block]
        chosen = []
        for i, (ls, rs) in enumerate(zip(lines, raw)):
            near = set()
            for j in (i - 2, i - 1, i + 1, i + 2):
                if 0 <= j < len(lines):
                    near.update(lines[j])
            keep = [r for l, r in zip(ls, rs) if l in near]
            if keep:
                chosen.append(keep[0])
            elif len(rs) == 1 and (block[i].end - block[i].start + 1) / fps >= min_alone_s:
                chosen.append(rs[0])          # Verse shown once but lasting long enough.
            else:
                chosen.append(None)           # Credits only.
        merged = []
        for s, line in zip(block, chosen):
            if line is None:
                continue
            if merged and norm(merged[-1].text) == norm(line) and (s.start - merged[-1].end) / fps <= gap_s:
                merged[-1].end, merged[-1].t_end = s.end, s.t_end
                merged[-1].notes.append("song_merged")
                continue
            if s.text != line:
                s.notes.append("song_line")
                s.text = line
            merged.append(s)
        out.extend(merged)
        block.clear()

    for s in events:
        if inside(s):
            block.append(s)
        else:
            flush()
            out.append(s)
    flush()
    return out


def credit_spans(kept, fps, window_s=15.0, min_hits=5):
    """Frame spans where credit crops accumulate: multiple read lines or
    lines discarded as unstable/out-of-place. Typically the ending."""
    hits = sorted(s.start for s in kept
                  if getattr(s, "raw_n", 0) >= 3 or any(n.startswith(("credits_filtered", "unstable_lines")) for n in s.notes))
    spans, cur = [], []
    for f in hits:
        if cur and f - cur[-1] > window_s * fps:
            if len(cur) >= min_hits:
                spans.append((cur[0], cur[-1]))
            cur = []
        cur.append(f)
    if len(cur) >= min_hits:
        spans.append((cur[0], cur[-1]))
    return spans


def ending_filter(events, spans, fps, base, h, log=None):
    """Within each credit span, keep only text on the episode's dialogue baseline
    (where lyrics appear); scrolling credits are excluded."""
    out = [(a, b, base, h) for a, b in spans] if base is not None and h else []
    if log:
        for a, b, *_ in out:
            log(f"      credit segment {a}-{b}: keeping baseline y≈{base:.0f} (h≈{h:.0f})")
    if not out:
        return events
    kept = []
    for s in events:
        span = next(((base, h) for a, b, base, h in out if a <= s.start <= b), None)
        if span is None or not getattr(s, "lines", None) or any(l.get("cy") is None for l in s.lines):
            kept.append(s)
            continue
        base, h = span
        lines = [l for l in s.lines if abs(l["cy"] - base) <= 0.6 * h]
        if not lines:
            continue    # Credits only.
        if len(lines) < len(s.lines):
            s.notes.append(f"ending_filtered={len(s.lines) - len(lines)}")
            s.text = "\n".join(l["text"] for l in lines)
        kept.append(s)
    return kept


def ts_ass(s: float) -> str:
    cs = int(round(s * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ts_srt(s: float) -> str:
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_ass(path: Path, rows, style=None):
    st = {"font": "CTMercurius-Medium", "size": 56, "margin_v": 81, **(style or {})}
    head = ("[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
            "PlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
            "MarginR, MarginV, Encoding\n"
            f"Style: Dialogues,{st['font']},{st['size']},&H00FFFFFF,&H000000FF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,"
            f"1,1.68,0.85,2,15,15,{st['margin_v']},1\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    body = "".join(f"Dialogue: 0,{ts_ass(r['start'])},{ts_ass(r['end'])},Dialogues,,0,0,0,,"
                   f"{r['text'].replace(chr(10), chr(92) + 'N').replace('{', '(').replace('}', ')')}\n" for r in rows)
    path.write_text(head + body, encoding="utf-8-sig")


def write_srt(path: Path, rows):
    path.write_text("".join(f"{i}\n{ts_srt(r['start'])} --> {ts_srt(r['end'])}\n{r['text']}\n\n"
                            for i, r in enumerate(rows, 1)), encoding="utf-8-sig")
