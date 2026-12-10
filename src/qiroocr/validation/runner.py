from __future__ import annotations
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import threading
import time
from difflib import SequenceMatcher
from .client import OneJevClient, ValidationUnavailable, backend_of, model_signature, validation_client
from .runtime import LocalRuntime


def fingerprint(sub, cfg):
    parts=['visual-policy-v6-flash',cfg.get('reject_flash',True),cfg.get('flash_max_frames',2),cfg.get("language_once",True),cfg.get('simple_samples',3),cfg.get('skip_confident',False),cfg.get('language_check',True),cfg.get('quarantine_noise',True),cfg.get('expected_languages','zh_en'),cfg.get('language_threshold',.9),sub.text,sub.lens_text,sub.frame_start,sub.frame_end,sub.boxes,
        cfg.get("quantization"),cfg.get("confirm_threshold",.98),cfg.get("presence_threshold",.5),cfg.get("reject_empty",True),model_signature(cfg),cfg.get("model","0.8b"),[c.get("text") for c in sub.candidates]]
    if cfg.get("speed_skip_repeated",False): parts.append("speed-skip-repeated")
    if cfg.get("speed_jpeg",False): parts.append("speed-jpeg-q95")
    if cfg.get("selective",False):
        parts.append(["selective",cfg.get("selective_conf",.97),cfg.get("selective_min_frames",8),cfg.get("selective_min_chars",3),cfg.get("selective_mode","balanced"),cfg.get("selective_flash_conf",.90)])
    return hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest()


def _cancel(is_cancelled):
    if is_cancelled and is_cancelled():
        from qiroocr.extraction.pipeline import ExtractionCancelled
        raise ExtractionCancelled()


def _skip_repeated(sub, previous, simple, enabled):
    """Conservative shortcut: only repeat a confirmed reading from the same zone."""
    return bool(enabled and previous is not None and simple and sub.event_kind == "dialogue"
                and sub.text and sub.text == previous.text and sub.zone_id == previous.zone_id
                and previous.validation_status == "confirmed" and not previous.deleted
                and float(sub.confidence or 0) >= .98)


def selective_ids(by_zone, settings):
    """Return object ids that require queries; neighbors expand only once."""
    from qiroocr.extraction.postprocess import fold
    selected=set()
    max_frames=int(settings.get("selective_min_frames",8))
    for rows in by_zone.values():
        rows=sorted((s for s in rows if not s.deleted), key=lambda s:s.frame_start)
        if settings.get("selective_mode", "balanced") == "flash":
            for i, s in enumerate(rows):
                duration = s.frame_end - s.frame_start + 1
                different_neighbor = any(
                    0 <= j < len(rows) and SequenceMatcher(None, s.text, rows[j].text).ratio() < .8
                    for j in (i - 1, i + 1)
                )
                conflicting_readings = any(
                    c.get("text") and fold(str(c.get("text", ""))) != fold(s.text) and float(c.get("confidence", 0) or 0) >= 0.85
                    for c in s.candidates
                )
                if (duration <= max_frames
                    or len("".join(s.text.split())) < int(settings.get("selective_min_chars", 3))
                    or float(s.confidence or 0) < float(settings.get("selective_flash_conf", .90))
                    or (s.event_kind != "dialogue" and not s.validation.get("local_fast_sign"))
                    or bool(s.validation.get("zone_outlier"))
                    or conflicting_readings
                    or (duration <= max_frames * 3 and different_neighbor)):
                    selected.add(id(s))
            continue
        base=set()
        for i,s in enumerate(rows):
            readings={str(c.get("text", "")) for c in s.candidates}
            if (float(s.confidence or 0)<float(settings.get("selective_conf",.97))
                or s.frame_end-s.frame_start+1<=max_frames
                or len("".join(s.text.split()))<int(settings.get("selective_min_chars",3))
                or bool(s.validation.get("zone_outlier"))
                or len(readings)>1 or (s.event_kind!="dialogue" and not s.validation.get("local_fast_sign"))):
                base.add(i)
        run=[]
        for i in range(len(rows)+1):
            if i<len(rows) and rows[i].frame_end-rows[i].frame_start+1<=max_frames*3:
                run.append(i)
            else:
                if len(run)>=3: base.update(run)
                run=[]
        chosen=set(base)
        for i in base:
            for j in (i-1,i+1):
                if 0<=j<len(rows) and SequenceMatcher(None,rows[i].text,rows[j].text).ratio()<.8:
                    chosen.add(j)
        selected.update(id(rows[i]) for i in chosen)
    return selected


def validation_targets(by_zone, settings):
    if not settings.get("selective",False):
        return [s for rows in by_zone.values() for s in rows if not s.deleted]
    selected=selective_ids(by_zone,settings)
    return [s for rows in by_zone.values() for s in rows if not s.deleted and id(s) in selected]


def apply_decisions(sub, decisions, cfg):
    """Only corroborated real OCR candidates can replace a transcription."""
    threshold=float(cfg.get("confirm_threshold",.98))
    sub.validation["decisions"]=decisions
    from .noise import reject_empty,reject_flash,suspicious_text,quarantine_visual_noise,reject_visual_non_dialogue
    if reject_empty(sub,decisions,cfg):return
    if quarantine_visual_noise(sub,decisions,cfg):return
    if reject_flash(sub,decisions,cfg):return
    if reject_visual_non_dialogue(sub,decisions,cfg):return
    good=[d for d in decisions if d["has_text"]>=float(cfg.get("presence_threshold",.5)) and d["reading_probability"]>=threshold and d["text"]]
    from .language import language_issue
    reading=good[0]['text'] if good and len({d['text'] for d in good})==1 else sub.text
    issue=language_issue(reading,decisions,cfg)
    if cfg.get('language_check',False):
        sub.validation['language']={'expected':cfg.get('expected_languages','zh_en'),'issue':issue,'frames':[{'frame':d.get('frame'),'language':d.get('language'),'probability':d.get('language_probability')} for d in decisions]}
    if not issue and len(good)==len(decisions) and len(good)>=2 and len({d["text"] for d in good})==1:
        selected=good[0]["text"]
        allowed={sub.paddle_text,sub.text,*[c["text"] for c in sub.candidates]}
        if selected in allowed:
            if selected!=sub.text and not sub.edited and cfg.get("auto_correct",True) and all(d["has_text"]>=.95 for d in good):
                sub.onejev_text=selected
                sub.text,sub.source=selected,"lens" if selected==sub.lens_text else "onejev"
            sub.validation_status="confirmed" if selected==sub.text else "review"
        else:
            sub.validation_status="review"
    else:
        sub.validation_status="review"
    if sub.validation_status=="review" and not issue and len(decisions)>=2:
        # Confirming the current reading needs less certainty than changing it: if every sample reads
        # the exact existing text (>= 0.90), mark confirmed. Replacing still requires 0.98.
        keep=float(cfg.get("keep_threshold",.90))
        presence=float(cfg.get("presence_threshold",.5))
        if all(d["has_text"]>=presence and d["text"]==sub.text and d["reading_probability"]>=keep for d in decisions):
            sub.validation_status="confirmed"
    kinds={d["kind"] for d in decisions if d["kind_probability"]>=threshold}
    if bool(cfg.get("reclassify_zone_signs", False)) and not issue and len(good)==len(decisions) and all(d["has_text"]>=.95 for d in good) and not sub.edited and kinds=={"sign"} and len(decisions)>=2 and all(d["kind_probability"]>=threshold for d in decisions):
        sub.event_kind="sign"
    if sub.validation.get("temporal_complete") and not sub.validation.get("temporal",{}).get("confirmed"):
        sub.flagged="timing boundaries to review"
    if sub.validation_status=="review":
        sub.flagged="visual validation pending"+("; timing boundaries to review" if sub.validation.get("temporal_complete") and not sub.validation.get("temporal",{}).get("confirmed") else "")
        if suspicious_text(sub.text):sub.flagged+='; abnormal character repetition'
        if issue:sub.flagged+='; '+issue


def validate_all(video_path,zones,by_zone,cfg,progress=None,is_cancelled=None,checkpoint=None,client=None,roi_cache=None,info=None):
    from qiroocr.extraction.timeline import AvCapture
    from qiroocr.lens.crops import crop_for, tighten
    import cv2
    settings=dict(cfg.validation)
    globals_cfg = getattr(cfg, "globals", None) or {}
    global_lang = str(globals_cfg.get("lang") or "").strip().lower()
    if global_lang and "lang" not in settings:
        settings["lang"] = global_lang
    repeated_enabled=settings.get("speed_skip_repeated",False)
    validation_key=lambda sub: fingerprint(sub,settings)
    if not settings.get("enabled",True): return
    subs=validation_targets(by_zone,settings)
    if not subs: return
    zones=with_sign_zone(video_path,zones,by_zone)
    zone_map={z.id:z for z in zones}
    use_qiro = client is None and backend_of(settings) == "qirojudge"
    runtime=LocalRuntime(settings,is_cancelled) if not use_qiro and (client is None or getattr(client,"backend","")!="qirojudge") else None
    owned_client=client is None
    client=client or (validation_client(settings,is_cancelled) if use_qiro else OneJevClient(settings,is_cancelled))
    capture=None
    restarts=[0]
    previous_validated={}
    _cancel(is_cancelled)
    if all(s.validation.get("fingerprint")==validation_key(s) and s.validation_status in ("confirmed","review") for s in subs): return
    try:
        try:
            client.ping()
        except ValidationUnavailable as exc:
            if not (exc.unreachable or exc.occupied): raise
            if not owned_client or not settings.get("auto_start",True) or runtime is None: raise
            if progress: progress("validate",0,len(subs),"Loading local OneJev…")
            runtime.start()
            client.ping()
        def _get_capture():
            nonlocal capture
            if capture is None:
                capture = AvCapture(video_path, is_cancelled)
            return capture
        if roi_cache is None:
            _get_capture()
        n_total_frames = (int(info.num_frames) if info is not None and info.num_frames else None)
        workers = max(1, int(getattr(runtime, "parallel", 1) or 1) * max(1, int(getattr(runtime, "qev_workers", 1) or 1))) if runtime is not None else 1
        if getattr(client, "backend", "") in ("gemini", "qirojudge") or repeated_enabled:
            workers = 1
        restart_lock = threading.Lock()

        def _inspect_with_retry(image, texts, ask):
            if getattr(client, "backend", "") == "gemini":
                last_exc = None
                for delay in (5.0, 15.0, 30.0, None):
                    try:
                        return client.inspect(image, texts, language=ask)
                    except ValidationUnavailable as exc:
                        last_exc = exc
                        if delay is None:
                            break
                        if progress:
                            progress("validate", 0, len(subs), f"Gemini retrying in {int(delay)}s...")
                        rem = delay
                        while rem > 0:
                            _cancel(is_cancelled)
                            step = min(0.5, rem)
                            time.sleep(step)
                            rem -= step
                return {"_gemini_fallback": True, "error": str(last_exc or "Gemini unavailable")}
            with restart_lock:
                gen = restarts[0]
            try:
                return client.inspect(image, texts, language=ask)
            except ValidationUnavailable:
                with restart_lock:
                    if not owned_client or not settings.get("auto_start", True) or restarts[0] >= 2:
                        raise
                    if restarts[0] == gen:
                        restarts[0] += 1
                        if progress:
                            progress("validate", 0, len(subs), "OneJev exited; restarting…")
                        from .runtime import _shutdown_shared
                        _shutdown_shared()
                        rt = LocalRuntime(settings, is_cancelled)
                        rt.start()
                        client.ping()
                return client.inspect(image, texts, language=ask)

        local_rois: dict[tuple[str, int], np.ndarray] = {}

        def _crop_from_zone_roi(zone_roi, sub_obj, frame_idx: int, crop_cfg_obj: dict):
            image = zone_roi
            if crop_cfg_obj.get("tight_crop", True) and sub_obj.boxes:
                from qiroocr.extraction.signs import boxes_for
                boxes = boxes_for(sub_obj, frame_idx) if sub_obj.event_kind == "sign" else sub_obj.boxes
                image = tighten(image, boxes, int(crop_cfg_obj.get("crop_padding", 12)))
            min_h = int(crop_cfg_obj.get("min_height", 64))
            if min_h and image.shape[0] < min_h:
                factor = min_h / image.shape[0]
                image = cv2.resize(image, (int(image.shape[1] * factor), min_h), interpolation=cv2.INTER_CUBIC)
            return image

        def _prefetch_samples(sub_samples: list[tuple[object, list[int]]]) -> None:
            miss_by_frame: dict[int, list[str]] = {}
            seen_zf: set[tuple[str, int]] = set()
            for sub_obj, frames_list in sub_samples:
                if sub_obj.event_kind == "sign":
                    continue
                for f in frames_list:
                    zf = (sub_obj.zone_id, f)
                    if zf in seen_zf or zf in local_rois:
                        continue
                    seen_zf.add(zf)
                    if roi_cache is not None and roi_cache.get(sub_obj.zone_id, f) is not None:
                        continue
                    miss_by_frame.setdefault(f, []).append(sub_obj.zone_id)
            if not miss_by_frame:
                return
            cap_obj = _get_capture()
            can_view = hasattr(cap_obj, "read_view")
            can_crop = hasattr(cap_obj, "read_crop")
            cap_w = int(cap_obj.get(3) or 0) if (can_view or can_crop) else 0
            cap_h = int(cap_obj.get(4) or 0) if (can_view or can_crop) else 0
            for f in sorted(miss_by_frame.keys()):
                _cancel(is_cancelled)
                cap_obj.set(1, f)
                zids = miss_by_frame[f]
                if can_crop and cap_w > 0 and cap_h > 0 and len(zids) == 1:
                    zid = zids[0]
                    x, y, w, h = zone_map[zid].clamped(cap_w, cap_h)
                    ok, roi = cap_obj.read_crop(x, y, w, h)
                    if ok and roi is not None:
                        local_rois[(zid, f)] = roi
                        if roi_cache is not None:
                            roi_cache.put(zid, f, roi)
                    continue
                if can_view:
                    ok, view = cap_obj.read_view()
                    if ok and view is not None:
                        vh, vw = view.shape[0], view.shape[1]
                        for zid in zids:
                            x, y, w, h = zone_map[zid].clamped(vw, vh)
                            roi = view.crop_bgr(x, y, x + w, y + h)
                            local_rois[(zid, f)] = roi
                            if roi_cache is not None:
                                roi_cache.put(zid, f, roi)
                    continue
                ok, raw_img = cap_obj.read()
                if ok and raw_img is not None:
                    vh, vw = raw_img.shape[0], raw_img.shape[1]
                    for zid in zids:
                        x, y, w, h = zone_map[zid].clamped(vw, vh)
                        roi = raw_img[y:y + h, x:x + w].copy()
                        local_rois[(zid, f)] = roi
                        if roi_cache is not None:
                            roi_cache.put(zid, f, roi)

        def _prepare_sub(i, sub, prefetch_only: bool = False):
            key = validation_key(sub)
            if sub.validation.get("fingerprint") == key and sub.validation_status in ("confirmed", "review"):
                return ("done", None)
            if not sub.original:
                sub.original = sub.snapshot()
            if sub.zone_id not in zone_map:
                sub.validation_status = "review"
                sub.flagged = "Validation zone unavailable"
                return ("done", None)
            readings = {c.get("text") for c in [*sub.candidates, *sub.validation.get("changes", [])]}
            simple = (
                readings <= {sub.text}
                and (not sub.lens_text or sub.lens_text.strip() == sub.text.strip())
                and sub.paddle_text == sub.text
                and sub.event_kind != "sign"
            )
            if (
                not settings.get("selective", False)
                and _skip_repeated(sub, previous_validated.get(sub.zone_id), simple, repeated_enabled)
            ):
                sub.validation_status = "confirmed"
                sub.validation["skipped"] = "repeated"
                sub.validation["fingerprint"] = key
                if progress:
                    progress("validate", i + 1, len(subs), f"confirmed (repeated) · {sub.zone_name}")
                if checkpoint:
                    checkpoint()
                return ("done", None)
            if (
                not settings.get("selective", False)
                and settings.get("skip_confident", True)
                and simple
                and sub.validation.get("mask_clean")
                and float(sub.confidence or 0) >= float(settings.get("skip_confident_min", .98))
            ):
                sub.validation_status = "confirmed"
                sub.validation["skipped"] = "confident"
                sub.validation["fingerprint"] = key
                if progress:
                    progress("validate", i + 1, len(subs), f"confirmed (alta confianza) · {sub.zone_name}")
                if checkpoint:
                    checkpoint()
                return ("done", None)
            texts = list(dict.fromkeys([
                sub.text,
                sub.paddle_text,
                *([sub.lens_text] if sub.lens_text else []),
                *[c["text"] for c in sub.candidates],
            ]))
            truncated = len(texts) > 6
            texts = texts[:6]
            samples = sorted({
                f
                for f in [
                    sub.frame_start,
                    sub.best_frame,
                    sub.frame_end,
                    *[int(c["frame"]) for c in sub.candidates if c.get("frame") is not None],
                    *[int(c["frame"]) for c in sub.validation.get("changes", [])],
                ]
                if sub.frame_start <= f <= sub.frame_end
            })
            if int(settings.get("simple_samples", 2)) == 2 and simple and len(samples) > 2:
                best = sub.best_frame if sub.best_frame in samples else samples[len(samples) // 2]
                span = sub.frame_end - sub.frame_start
                other = (sub.frame_end - span // 4) if best <= sub.frame_start + span // 2 else (sub.frame_start + span // 4)
                samples = sorted({best, other}) if other != best else [samples[0], samples[-1]]
            if len(samples) < 2:
                sub.validation_status = "review"
                sub.flagged = "Event too short to confirm by consensus"
                total_f = n_total_frames if n_total_frames is not None else len(_get_capture().timeline.times)
                samples = sorted(set(samples + [max(0, sub.frame_start - 1), min(total_f - 1, sub.frame_end + 1)]))
            lang_frame = sub.best_frame if sub.best_frame in samples else samples[len(samples) // 2]
            zone_lang = zone_map[sub.zone_id].effective("lang", globals_cfg) or "ch"
            sample_crops = []
            if prefetch_only:
                return ("plan", (i, sub, texts, truncated, samples, lang_frame, zone_lang))
            for frame in samples:
                _cancel(is_cancelled)
                crop_cfg = dict(cfg.lens)
                if sub.event_kind == "sign":
                    crop_cfg["crop_padding"] = max(80, int(crop_cfg.get("crop_padding", 12)))
                cached_roi = local_rois.get((sub.zone_id, frame))
                if cached_roi is None and roi_cache is not None:
                    cached_roi = roi_cache.get(sub.zone_id, frame)
                if cached_roi is not None and cached_roi.size > 0 and sub.event_kind != "sign":
                    image = _crop_from_zone_roi(cached_roi, sub, frame, crop_cfg)
                elif cached_roi is not None and cached_roi.size > 0:
                    image = _crop_from_zone_roi(cached_roi, sub, frame, crop_cfg)
                else:
                    previous = sub.best_frame
                    try:
                        sub.best_frame = frame
                        image = crop_for(_get_capture(), sub, zone_map[sub.zone_id], crop_cfg)
                    finally:
                        sub.best_frame = previous
                if image is None:
                    raise ValidationUnavailable(f"Could not read frame {frame}")
                ask = (zone_lang if frame == lang_frame else False) if settings.get("language_once", True) else zone_lang
                sample_crops.append((frame, image, ask))
            return ("run", (i, sub, texts, truncated, sample_crops))

        def _finish_sub(i, sub, truncated, decisions):
            if any(d.get("_gemini_fallback") for d in decisions):
                sub.validation["decisions"] = decisions
                sub.validation_status = "review"
                sub.flagged = "Gemini validation unavailable (Paddle fallback)"
                previous_validated[sub.zone_id] = sub
                sub.validation["fingerprint"] = validation_key(sub)
                if progress:
                    progress("validate", i + 1, len(subs), f"{sub.validation_status} · {sub.zone_name}")
                if checkpoint:
                    checkpoint()
                return
            apply_decisions(sub, decisions, dict(settings, auto_correct=False) if truncated else settings)
            previous_validated[sub.zone_id] = sub
            if truncated and not sub.deleted:
                sub.validation_status = "review"
                sub.flagged = "more than six candidates: partial comparison"
            sub.validation["fingerprint"] = validation_key(sub)
            if progress:
                progress("validate", i + 1, len(subs), f"{sub.validation_status} · {sub.zone_name}")
            if checkpoint:
                checkpoint()

        if hasattr(client, "inspect_batch") and not repeated_enabled:
            pending_subs = []

            def _flush_batch():
                if not pending_subs:
                    return
                flat_items = []
                spans = []
                for sub_i, sub_obj, texts_obj, trunc_obj, sample_list in pending_subs:
                    start_idx = len(flat_items)
                    for _frame, img, ask in sample_list:
                        flat_items.append((img, texts_obj, ask))
                    spans.append((sub_i, sub_obj, trunc_obj, sample_list, start_idx, len(flat_items)))
                batch_decisions = client.inspect_batch(flat_items)
                for sub_i, sub_obj, trunc_obj, sample_list, s_off, e_off in spans:
                    decs = []
                    for (frame_idx, _, _), dec in zip(sample_list, batch_decisions[s_off:e_off]):
                        dec["frame"] = frame_idx
                        decs.append(dec)
                    _finish_sub(sub_i, sub_obj, trunc_obj, decs)
                pending_subs.clear()

            planned_subs = []
            for i, sub in enumerate(subs):
                _cancel(is_cancelled)
                kind, payload = _prepare_sub(i, sub, prefetch_only=True)
                if kind == "done":
                    continue
                planned_subs.append(payload)
            if planned_subs:
                _prefetch_samples([(pl[1], pl[4]) for pl in planned_subs])
            for i, sub_obj, texts_obj, trunc_obj, samples_list, lang_f, z_lang in planned_subs:
                _cancel(is_cancelled)
                crop_cfg_base = dict(cfg.lens)
                if sub_obj.event_kind == "sign":
                    crop_cfg_base["crop_padding"] = max(80, int(crop_cfg_base.get("crop_padding", 12)))
                sample_list = []
                for frame in samples_list:
                    _cancel(is_cancelled)
                    cached_roi = local_rois.get((sub_obj.zone_id, frame))
                    if cached_roi is None and roi_cache is not None:
                        cached_roi = roi_cache.get(sub_obj.zone_id, frame)
                    if cached_roi is not None and cached_roi.size > 0:
                        image = _crop_from_zone_roi(cached_roi, sub_obj, frame, crop_cfg_base)
                    else:
                        previous = sub_obj.best_frame
                        try:
                            sub_obj.best_frame = frame
                            image = crop_for(_get_capture(), sub_obj, zone_map[sub_obj.zone_id], crop_cfg_base)
                        finally:
                            sub_obj.best_frame = previous
                    if image is None:
                        raise ValidationUnavailable(f"Could not read frame {frame}")
                    ask = (z_lang if frame == lang_f else False) if settings.get("language_once", True) else z_lang
                    sample_list.append((frame, image, ask))
                pending_subs.append((i, sub_obj, texts_obj, trunc_obj, sample_list))
                if len(pending_subs) >= 64:
                    _flush_batch()
            _flush_batch()
        elif workers <= 1:
            for i, sub in enumerate(subs):
                _cancel(is_cancelled)
                kind, payload = _prepare_sub(i, sub)
                if kind == "done":
                    continue
                _, sub, texts, truncated, sample_crops = payload
                decisions = []
                for frame, image, ask in sample_crops:
                    _cancel(is_cancelled)
                    decision = _inspect_with_retry(image, texts, ask)
                    decision["frame"] = frame
                    decisions.append(decision)
                _finish_sub(i, sub, truncated, decisions)
        else:
            max_in_flight = max(workers * 4, 8)
            pending_entries: list[list | None] = []
            next_finish = [0]
            in_flight: dict = {}

            def _drain_ready():
                while next_finish[0] < len(pending_entries):
                    entry = pending_entries[next_finish[0]]
                    if entry is None:
                        next_finish[0] += 1
                        continue
                    if entry[5][0] > 0:
                        break
                    sub_idx, sub_obj, _, trunc, results_list, _ = entry
                    _finish_sub(sub_idx, sub_obj, trunc, results_list)
                    pending_entries[next_finish[0]] = None
                    next_finish[0] += 1

            def _collect_done(done_futs):
                for fut in done_futs:
                    sub_pos, sample_pos, frame = in_flight.pop(fut)
                    dec = fut.result()
                    dec["frame"] = frame
                    entry = pending_entries[sub_pos]
                    entry[4][sample_pos] = dec
                    entry[5][0] -= 1
                _drain_ready()

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, sub in enumerate(subs):
                    _cancel(is_cancelled)
                    while len(in_flight) >= max_in_flight:
                        _cancel(is_cancelled)
                        done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                        _collect_done(done_futs)
                    kind, payload = _prepare_sub(i, sub)
                    if kind == "done":
                        pending_entries.append(None)
                        _drain_ready()
                        continue
                    _, sub_obj, texts, truncated, sample_crops = payload
                    sub_pos = len(pending_entries)
                    results_list = [None] * len(sample_crops)
                    pending_entries.append([i, sub_obj, texts, truncated, results_list, [len(sample_crops)]])
                    for sample_pos, (frame, image, ask) in enumerate(sample_crops):
                        fut = pool.submit(_inspect_with_retry, image, texts, ask)
                        in_flight[fut] = (sub_pos, sample_pos, frame)
                    ready_now = [f for f in list(in_flight.keys()) if f.done()]
                    if ready_now:
                        _collect_done(ready_now)
                while in_flight:
                    _cancel(is_cancelled)
                    done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    _collect_done(done_futs)
                _drain_ready()
    except ValidationUnavailable as exc:
        for sub in subs:
            if sub.validation_status=="pending":
                sub.validation_status="failed"
                sub.validation["error"]=str(exc)
        if checkpoint: checkpoint()
        if settings.get("on_failure","pause")!="continue": raise
        if progress: progress("validate",0,len(subs),f"Continuing without validation as configured: {exc}")
    finally:
        if capture: capture.release()
        if runtime is not None: runtime.close()


def _make_ocr_pool(cfg, is_cancelled, ocr_reuse_cache=None):
    from qiroocr.extraction.paddle_runner import OcrPool
    pool = OcrPool(cfg.globals.get("device", "auto"), is_cancelled=is_cancelled)
    pool.reuse_kernels = cfg.globals.get("speed_reuse_kernels", False)
    if ocr_reuse_cache is not None:
        pool.reuse_cache = ocr_reuse_cache
    if hasattr(pool, "models"):
        pool.models = cfg.globals.get("ocr_models", "auto")
        pool.backend = cfg.globals.get("ocr_backend", "auto")
        pool.onnx_device = cfg.globals.get("ocr_onnx_device", "auto")
    return pool


def _ocr_chunk_workers(cfg, on_cpu: bool) -> int:
    if on_cpu:
        return 1
    raw = str(cfg.globals.get("ocr_chunks", "1") or "1").strip().lower()
    if raw == "auto":
        from .runtime import detect_gpu_vram_mb
        vram = detect_gpu_vram_mb()
        if vram >= 40000:
            return 4
        if vram >= 11500:
            return 3
        if vram >= 8000:
            return 2
        if vram == 0 and str(cfg.globals.get("ocr_backend", "auto")).lower() != "paddle":
            from qiroocr.extraction.hardware import resolve_perf_profile
            return int(resolve_perf_profile(cfg.globals).get("ocr_chunks", 1))
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


def refine_boundaries(video_path,zones,by_zone,cfg,progress=None,is_cancelled=None,checkpoint=None,ocr_reuse_cache=None,shared_pool=None,roi_cache=None,ocr_frame_cache=None):
    """Re-read every frame around both edges; retain ambiguous proposals."""
    from qiroocr.extraction.timeline import AvCapture
    from qiroocr.extraction.signs import boxes_for
    from qiroocr.lens.crops import tighten
    settings=cfg.validation
    if not settings.get("enabled",True): return
    _cancel(is_cancelled)
    zones=with_sign_zone(video_path,zones,by_zone)
    zone_map={z.id:z for z in zones}
    subs=[s for rows in by_zone.values() for s in rows if not s.deleted and not s.edited]
    pending_subs = []
    done_count = [0]
    for i, sub in enumerate(subs):
        _cancel(is_cancelled)
        if sub.validation.get("temporal_complete"):
            done_count[0] += 1
            continue
        if sub.validation.get("mask_clean") and settings.get("skip_clean_boundaries", True):
            # Crisp transitions by text mask: start/end frames are already exact; only fades and
            # ambiguous boundaries need frame-by-frame review.
            sub.validation["temporal"]={"proposed_start":sub.frame_start,"proposed_end":sub.frame_end,
                                          "confirmed":True,"skipped":"mask_clean"}
            sub.validation["temporal_complete"]=True
            done_count[0] += 1
            if progress: progress("temporal",i+1,len(subs),"Frame boundaries (clean cut)")
            continue
        if zone_map.get(sub.zone_id) is None:
            done_count[0] += 1
            continue
        pending_subs.append((i, sub))
    if not pending_subs and not cfg.grouping.get("stable_dialogues", True):
        return
    capture=AvCapture(video_path,is_cancelled)
    owns_pool = shared_pool is None
    pool = shared_pool if shared_pool is not None else _make_ocr_pool(cfg,is_cancelled,ocr_reuse_cache)
    window = max(5, int(cfg.globals.get("frames_to_skip", 0)) + 4)
    bsize = max(16, int(cfg.globals.get("batch_size", 16)))
    status_dev = str(getattr(pool, "status", {}).get("device", ""))
    on_cpu = str(cfg.globals.get("device", "auto")).lower() == "cpu" or status_dev.startswith("cpu")
    if on_cpu or len(pending_subs) < 12:
        t_workers = 1
    else:
        t_workers = min(_ocr_chunk_workers(cfg, on_cpu=False), max(1, len(pending_subs) // 8))
    prog_lock = threading.Lock()
    try:
        if pending_subs:
            ordered = sorted(pending_subs, key=lambda item: (item[1].frame_start, item[1].frame_end, item[0]))
            slices = [ordered[k::t_workers] for k in range(t_workers)] if t_workers == 1 else [
                ordered[(len(ordered) * k) // t_workers:(len(ordered) * (k + 1)) // t_workers]
                for k in range(t_workers)
            ]
            slices = [sl for sl in slices if sl]

            def _refine_slice(slice_items, cap_obj, pool_obj, close_cap: bool, close_pool: bool):
                try:
                    n_frames = len(cap_obj.timeline.times)
                    by_frame_need: dict[int, list[tuple[tuple, object, object, str]]] = {}
                    seen_keys: set[tuple] = set()
                    sub_plan = []
                    local_cache: dict[tuple, tuple[str, float]] = {}

                    for orig_idx, sub in slice_items:
                        _cancel(is_cancelled)
                        zone = zone_map[sub.zone_id]
                        if not sub.original:
                            sub.original = sub.snapshot()
                        start_lo = max(0, sub.frame_start - window)
                        start_hi = min(n_frames - 1, sub.frame_start + window)
                        end_lo = max(0, sub.frame_end - window)
                        end_hi = min(n_frames - 1, sub.frame_end + window)
                        stage_a_frames = sorted({
                            f for f in (sub.frame_start - 1, sub.frame_start, sub.frame_end, sub.frame_end + 1)
                            if 0 <= f < n_frames
                        })
                        all_edge_frames = sorted(set(range(start_lo, start_hi + 1)) | set(range(end_lo, end_hi + 1)))
                        lang = zone.effective("lang", cfg.globals) or "ch"
                        box_key = tuple(tuple(p) for box in sub.boxes for p in box) if sub.event_kind == "sign" else ()
                        expected_ns = "".join(sub.text.split())
                        frame_keys: dict[int, tuple] = {}
                        for frame in all_edge_frames:
                            key = (sub.zone_id, frame, box_key)
                            frame_keys[frame] = key
                            if key not in local_cache and ocr_frame_cache is not None and (not sub.boxes or sub.event_kind == "dialogue"):
                                cached_ocr = ocr_frame_cache.get((sub.zone_id, frame))
                                if cached_ocr is not None:
                                    c_txt, c_conf = cached_ocr
                                    if (not c_txt and c_conf == 0.0 and not sub.boxes) or (
                                        c_conf >= 0.90 and SequenceMatcher(None, expected_ns, "".join(c_txt.split())).ratio() >= 0.98
                                    ):
                                        local_cache[key] = (c_txt, c_conf)
                            if key not in local_cache and key not in seen_keys:
                                seen_keys.add(key)
                                by_frame_need[key] = (frame, zone, sub)
                        sub_plan.append((orig_idx, sub, zone, lang, stage_a_frames, all_edge_frames, frame_keys))

                    # Lazy on-demand crop materializer: roi_cache first; remaining requested frames read in one monotonic sweep.
                    crop_cache: dict[tuple, object] = {}

                    def _ensure_crops(mkeys: list[tuple]) -> None:
                        miss_by_frame: dict[int, list[tuple[tuple, object, object]]] = {}
                        for mkey in mkeys:
                            if mkey in crop_cache or mkey in local_cache:
                                continue
                            spec = by_frame_need.get(mkey)
                            if spec is None:
                                continue
                            frame, zone, sub = spec
                            cached_img = roi_cache.get(sub.zone_id, frame) if roi_cache is not None else None
                            if cached_img is not None and cached_img.size > 0:
                                img = cached_img
                                if sub.boxes:
                                    img = tighten(img, boxes_for(sub, frame) if sub.event_kind == "sign" else sub.boxes,
                                                  32 if sub.event_kind == "sign" else 12)
                                crop_cache[mkey] = img
                            else:
                                miss_by_frame.setdefault(frame, []).append((mkey, zone, sub))
                        if not miss_by_frame:
                            return
                        can_view = hasattr(cap_obj, "read_view")
                        can_crop = hasattr(cap_obj, "read_crop")
                        cap_w = int(cap_obj.get(3) or 0) if (can_view or can_crop) else 0
                        cap_h = int(cap_obj.get(4) or 0) if (can_view or can_crop) else 0
                        for frame in sorted(miss_by_frame.keys()):
                            _cancel(is_cancelled)
                            cap_obj.set(1, frame)
                            entries = miss_by_frame[frame]
                            if can_crop and cap_w > 0 and cap_h > 0 and len(entries) == 1:
                                key, zone, sub = entries[0]
                                x, y, w, h = zone.clamped(cap_w, cap_h)
                                ok, image = cap_obj.read_crop(x, y, w, h)
                                if not ok or image is None:
                                    raise ValidationUnavailable(f"Could not verify frame {frame}")
                                if roi_cache is not None and (sub.frame_start - 1 <= frame <= sub.frame_end + 1):
                                    roi_cache.put(sub.zone_id, frame, image)
                                if sub.boxes:
                                    image = tighten(image, boxes_for(sub, frame) if sub.event_kind == "sign" else sub.boxes,
                                                    32 if sub.event_kind == "sign" else 12)
                                crop_cache[key] = image
                                continue
                            if can_view:
                                ok, view = cap_obj.read_view()
                                if not ok or view is None:
                                    raise ValidationUnavailable(f"Could not verify frame {frame}")
                                h_img, w_img = view.shape[0], view.shape[1]
                                for key, zone, sub in entries:
                                    x, y, w, h = zone.clamped(w_img, h_img)
                                    image = view.crop_bgr(x, y, x + w, y + h)
                                    if roi_cache is not None and (sub.frame_start - 1 <= frame <= sub.frame_end + 1):
                                        roi_cache.put(sub.zone_id, frame, image)
                                    if sub.boxes:
                                        image = tighten(image, boxes_for(sub, frame) if sub.event_kind == "sign" else sub.boxes,
                                                        32 if sub.event_kind == "sign" else 12)
                                    crop_cache[key] = image
                                continue
                            ok, raw_image = cap_obj.read()
                            if not ok:
                                raise ValidationUnavailable(f"Could not verify frame {frame}")
                            h_img, w_img = raw_image.shape[0], raw_image.shape[1]
                            for key, zone, sub in entries:
                                x, y, w, h = zone.clamped(w_img, h_img)
                                image = raw_image[y:y + h, x:x + w]
                                if roi_cache is not None and (sub.frame_start - 1 <= frame <= sub.frame_end + 1):
                                    roi_cache.put(sub.zone_id, frame, image)
                                if sub.boxes:
                                    image = tighten(image, boxes_for(sub, frame) if sub.event_kind == "sign" else sub.boxes,
                                                    32 if sub.event_kind == "sign" else 12)
                                crop_cache[key] = image

                    def _ocr_keys(keys_with_lang: list[tuple[tuple, str]]) -> None:
                        need_keys = [k for k, _ in keys_with_lang if k not in local_cache]
                        if need_keys:
                            _ensure_crops(need_keys)
                        by_l: dict[str, list[tuple[tuple, object]]] = {}
                        seen_batch: set[tuple] = set()
                        for mkey, lkey in keys_with_lang:
                            if mkey in local_cache or mkey in seen_batch:
                                continue
                            im = crop_cache.get(mkey)
                            if im is None:
                                continue
                            seen_batch.add(mkey)
                            by_l.setdefault(lkey, []).append((mkey, im))
                        for lkey, items in by_l.items():
                            for off in range(0, len(items), bsize):
                                _cancel(is_cancelled)
                                chunk = items[off:off + bsize]
                                batch_rows = pool_obj.batch(lkey, [im for _, im in chunk])
                                for (mkey, _), rows in zip(chunk, batch_rows):
                                    text = " ".join(row[1][0] for row in rows)
                                    conf = min((row[1][1] for row in rows), default=0)
                                    local_cache[mkey] = (text, conf)

                    # Materialize needed edge crops in a single monotonic forward pass (zero backward seeks),
                    # while keeping OCR itself two-stage (Stage A edges first, Stage B only on unconfirmed edges).
                    if by_frame_need:
                        _ensure_crops(list(by_frame_need.keys()))

                    # Stage A: probe exact edge boundaries {start-1, start, end, end+1} in big batches.
                    stage_a_req: list[tuple[tuple, str]] = []
                    for _orig_idx, _sub, _zone, lang, stage_a_frames, _all_f, frame_keys in sub_plan:
                        for f in stage_a_frames:
                            stage_a_req.append((frame_keys[f], lang))
                    _ocr_keys(stage_a_req)

                    def _make_row(expected_ns: str, mkey: tuple) -> dict:
                        text, conf = local_cache[mkey]
                        similarity = SequenceMatcher(None, expected_ns, "".join(text.split())).ratio()
                        return {"text": text, "confidence": conf, "similarity": similarity,
                                "match": similarity >= .98 and conf >= .9}

                    def _is_outside(row: dict | None) -> bool:
                        if row is None or row["match"]:
                            return False
                        txt = row["text"]
                        if not txt:
                            return True
                        conf = row["confidence"]
                        sim = row["similarity"]
                        if conf >= .9 and sim < .65:
                            return True
                        return len("".join(txt.split())) >= 3 and conf >= .75 and sim < .35

                    # Stage B: only expand/contract in the direction each unconfirmed edge actually walks.
                    stage_b_req: list[tuple[tuple, str]] = []
                    for _orig_idx, sub, _zone, lang, _sa, _all_f, frame_keys in sub_plan:
                        expected_ns = "".join(sub.text.split())
                        s_row = _make_row(expected_ns, frame_keys[sub.frame_start]) if sub.frame_start in frame_keys and frame_keys[sub.frame_start] in local_cache else None
                        sm1_row = _make_row(expected_ns, frame_keys[sub.frame_start - 1]) if (sub.frame_start - 1) in frame_keys and frame_keys[sub.frame_start - 1] in local_cache else None
                        start_done = bool(s_row and s_row["match"] and (sub.frame_start == 0 or _is_outside(sm1_row)))
                        if not start_done:
                            if s_row and s_row["match"]:
                                s_rng = range(max(0, sub.frame_start - window), sub.frame_start)
                            else:
                                s_rng = range(sub.frame_start + 1, min(sub.frame_end, sub.frame_start + window) + 1)
                            for f in s_rng:
                                if f in frame_keys and frame_keys[f] not in local_cache:
                                    stage_b_req.append((frame_keys[f], lang))
                        e_row = _make_row(expected_ns, frame_keys[sub.frame_end]) if sub.frame_end in frame_keys and frame_keys[sub.frame_end] in local_cache else None
                        ep1_row = _make_row(expected_ns, frame_keys[sub.frame_end + 1]) if (sub.frame_end + 1) in frame_keys and frame_keys[sub.frame_end + 1] in local_cache else None
                        end_done = bool(e_row and e_row["match"] and (sub.frame_end == n_frames - 1 or _is_outside(ep1_row)))
                        if not end_done:
                            if e_row and e_row["match"]:
                                e_rng = range(sub.frame_end + 1, min(n_frames - 1, sub.frame_end + window) + 1)
                            else:
                                e_rng = range(max(0, sub.frame_end - window), sub.frame_end)
                            for f in e_rng:
                                if f in frame_keys and frame_keys[f] not in local_cache:
                                    stage_b_req.append((frame_keys[f], lang))
                    if stage_b_req:
                        _ocr_keys(stage_b_req)

                    for orig_idx, sub, zone, lang, _sa, _all_f, frame_keys in sub_plan:
                        _cancel(is_cancelled)
                        expected = "".join(sub.text.split())
                        evidence = {}
                        for frame, key in frame_keys.items():
                            if key in local_cache:
                                evidence[frame] = _make_row(expected, key)
                        start, end = sub.frame_start, sub.frame_end
                        if evidence.get(start, {}).get("match"):
                            while evidence.get(start - 1, {}).get("match"): start -= 1
                        else:
                            while start <= min(end, sub.frame_start + window) and not evidence.get(start, {}).get("match"): start += 1
                        if evidence.get(end, {}).get("match"):
                            while evidence.get(end + 1, {}).get("match"): end += 1
                        else:
                            while end >= max(start, sub.frame_end - window) and not evidence.get(end, {}).get("match"): end -= 1
                        def outside(f_idx):
                            return _is_outside(evidence.get(f_idx))
                        confident = (start <= end and evidence.get(start, {}).get("match") and evidence.get(end, {}).get("match")
                                     and (start == 0 or outside(start - 1))
                                     and (end == n_frames - 1 or outside(end + 1)))
                        sub.validation["temporal"] = {"proposed_start": start, "proposed_end": end, "confirmed": confident,
                                                      "frames": {str(k): v for k, v in evidence.items()}}
                        if confident and settings.get("auto_correct", True):
                            sub.frame_start, sub.frame_end = start, end
                            cap_obj.timeline.apply(sub)
                        sub.validation["temporal_complete"] = True
                        with prog_lock:
                            done_count[0] += 1
                            if progress:
                                progress("temporal", done_count[0], len(subs), "Frame boundaries · " + str(pool_obj.status))
                            if checkpoint:
                                checkpoint()
                finally:
                    if close_cap:
                        try: cap_obj.release()
                        except Exception: pass
                    if close_pool:
                        try: pool_obj.close()
                        except Exception: pass

            if len(slices) <= 1:
                _refine_slice(slices[0], capture, pool, False, False)
            else:
                needed_langs = sorted({
                    (zone_map[s.zone_id].effective("lang", cfg.globals) or "ch")
                    for _, s in pending_subs
                    if s.zone_id in zone_map
                })
                can_inproc = (
                    callable(getattr(pool, "_should_use_in_process", None))
                    and bool(needed_langs)
                    and all(pool._should_use_in_process(lang) for lang in needed_langs)
                )
                if can_inproc:
                    for lang in needed_langs:
                        pool.get(lang)
                share_pool_across = bool(getattr(pool, "_local_engines", None))
                def _run_extra_slice(sl):
                    c2 = AvCapture(video_path, is_cancelled)
                    if share_pool_across:
                        return _refine_slice(sl, c2, pool, True, False)
                    p2 = _make_ocr_pool(cfg, is_cancelled, {} if ocr_reuse_cache is not None else None)
                    return _refine_slice(sl, c2, p2, True, True)

                import cv2
                prev_cv_t = cv2.getNumThreads()
                cv2.setNumThreads(1)
                try:
                    with ThreadPoolExecutor(max_workers=len(slices)) as tpool:
                        futs = [tpool.submit(_refine_slice, slices[0], capture, pool, False, False)]
                        for sl in slices[1:]:
                            futs.append(tpool.submit(_run_extra_slice, sl))
                        for fut in futs:
                            fut.result()
                finally:
                    cv2.setNumThreads(prev_cv_t)
        if cfg.grouping.get('stable_dialogues',True):
            from qiroocr.extraction.stable_dialogues import join_stable_dialogues, verify_gap
            for zone_id,rows in by_zone.items():
                zone=zone_map.get(zone_id)
                if zone is None:continue
                joined=join_stable_dialogues(rows,capture.timeline.fps_num/capture.timeline.fps_den,cfg,
                    lambda left,right,bridge:verify_gap(capture,pool,zone,left,right,bridge,cfg,is_cancelled),is_cancelled)
                if joined:
                    for sub in rows:capture.timeline.apply(sub)
                    if progress:progress('temporal',len(subs),len(subs),f'{joined} fragments merged with visual continuity')
                    if checkpoint:checkpoint()
    finally:
        capture.release()
        if owns_pool:
            pool.close()


def with_sign_zone(video_path,zones,by_zone):
    from qiroocr.extraction.signs import SIGN_ZONE,sign_zone
    if SIGN_ZONE in by_zone and not any(z.id==SIGN_ZONE for z in zones):
        from qiroocr.extraction.pipeline import probe
        info=probe(video_path)
        return [*zones,sign_zone(info.width,info.height)]
    return zones
