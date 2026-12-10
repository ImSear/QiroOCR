"""Join continuous or split adjacent captions after fast visual continuity verification."""
from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

from .grouping import Burst, apply_group
from .postprocess import fold, is_layout_recentered_jump, is_stage_pair, stage_frames_for


def norm(text: str) -> str:
    return "".join((text or "").split())


def _norm_fold(text: str) -> str:
    return fold(norm(text))


def _core(text: str) -> str:
    return fold("".join(c for c in (text or "") if c.isalnum()))


def _is_weak_bridge(sub) -> bool:
    """Short isolated OCR artifact (<=2 frames) that can sit between two halves of one caption."""
    if sub.edited or sub.event_kind != "dialogue" or sub.frame_end - sub.frame_start >= 4:
        return False
    from qiroocr.cleanup.language import script_of

    letters = [c for c in sub.text if script_of(c) is not None]
    latin_artifact = len(letters) <= 3 and all(script_of(c) == "latin" for c in letters) and not any(c.isdigit() for c in sub.text)
    if latin_artifact:
        return True
    return sub.frame_end - sub.frame_start <= 1 and float(sub.confidence or 0.0) < 0.85 and len(norm(sub.text)) <= 3


def _is_continuity_candidate(left, right, fps: float, settings: dict, stage_frames: int) -> tuple[bool, bool]:
    """Return ``(is_candidate, same_folded_text)`` for two sequential dialogue subs."""
    if left.deleted or right.deleted or left.edited or right.edited:
        return False, False
    if left.zone_id != right.zone_id or left.event_kind != "dialogue" or right.event_kind != "dialogue":
        return False, False
    if len(left.text.splitlines()) > 1 or len(right.text.splitlines()) > 1:
        return False, False

    fa = _norm_fold(left.text)
    fb = _norm_fold(right.text)
    if not fa or not fb:
        return False, False

    fps = fps or 25.0
    gap = right.frame_start - left.frame_end - 1
    same = fa == fb
    max_gap = round(fps * float(settings.get("stable_gap_s", 0.50))) if same else round(fps * float(settings.get("near_gap_s", 0.25)))
    max_span = round(fps * float(settings.get("stable_span_s", 15.0)))
    if gap > max_gap or (right.frame_end - left.frame_start + 1) > max_span:
        return False, False
    if same:
        return True, True

    if is_stage_pair(left, right, stage_frames):
        return False, False

    dur_l = left.frame_end - left.frame_start + 1
    dur_r = right.frame_end - right.frame_start + 1
    if dur_l >= 3 and dur_r >= 3 and is_layout_recentered_jump(left.text, left.boxes, right.text, right.boxes):
        return False, False
    if int(right.validation.get("gap_before_empty_frames", 0) or 0) >= 2 and dur_l >= 3 and dur_r >= 3:
        return False, False
    if (
        2 <= min(len(fa), len(fb))
        and max(len(fa), len(fb)) <= 3
        and not (fa in fb or fb in fa)
        and dur_l >= 4
        and dur_r >= 4
        and min(float(left.confidence or 0.0), float(right.confidence or 0.0)) >= 0.90
    ):
        return False, False
    if (
        (fa in fb or fb in fa)
        and dur_l >= stage_frames
        and dur_r >= stage_frames
        and min(float(left.confidence or 0.0), float(right.confidence or 0.0)) >= 0.94
    ):
        return False, False

    sim = SequenceMatcher(None, fa, fb, autojunk=False).ratio()
    ca, cb = _core(left.text), _core(right.text)
    core_sim = SequenceMatcher(None, ca, cb, autojunk=False).ratio() if (ca and cb) else 0.0
    contained = min(len(fa), len(fb)) >= 2 and (fa in fb or fb in fa)
    if sim >= 0.55 or core_sim >= 0.60 or contained:
        return True, False
    return False, False


def _pick_winner(left, right, same: bool, consensus_folded: str = ""):
    """Select the survivor between ``left`` and ``right`` when merging."""
    if same:
        if left.text != right.text and float(right.confidence or 0.0) > float(left.confidence or 0.0) + 0.02:
            return right
        return left

    def score(sub, other_text):
        raw = str(sub.text or "")
        nf = _norm_fold(raw)
        exact_consensus = int(bool(consensus_folded) and nf == consensus_folded)
        matches_consensus = int(bool(consensus_folded) and (
            nf == consensus_folded or SequenceMatcher(None, nf, consensus_folded, autojunk=False).ratio() >= 0.90
        ))
        other_raw = str(other_text or "")
        slash_noise = int(
            any(ch in raw for ch in ("/", "\\", "|"))
            and not any(ch in other_raw for ch in ("/", "\\", "|"))
            and len(_core(other_raw)) >= 2
            and _core(other_raw) in _core(raw)
        )
        alnum_n = len(_core(raw))
        conf = float(sub.confidence or 0.0)
        dur = max(1, sub.frame_end - sub.frame_start + 1)
        sustained_clean = int(dur >= 4 and conf >= 0.88 and not slash_noise)
        return (
            exact_consensus,
            matches_consensus,
            1 - slash_noise,
            sustained_clean,
            alnum_n,
            1 if conf >= 0.85 else 0,
            conf,
            dur - 1,
        )

    return left if score(left, right.text) >= score(right, left.text) else right


def _apply_merge(members: list, chosen, evidence: dict) -> None:
    """Reversibly merge ``members`` into ``chosen`` preserving pre-join undo history."""
    records = [m.to_dict() for m in members if m is not chosen]
    previous_undo = chosen.group_undo
    if not chosen.original:
        chosen.original = chosen.snapshot()
    apply_group(Burst(members=members), chosen=chosen)
    if previous_undo:
        new_ids = chosen.group_undo["members"]
        chosen.group_undo = previous_undo
        chosen.group_undo["members"] = list(dict.fromkeys(previous_undo.get("members", []) + new_ids))
    chosen.validation.setdefault("stable_join_members", []).extend(records)
    chosen.validation.setdefault("stable_join_evidence", []).append(evidence)
    chosen.validation.pop("fingerprint", None)
    chosen.validation.pop("temporal_complete", None)
    chosen.validation_status = "pending"
    chosen.flagged = "Fragments merged after checking intermediate frames"
    times_start = [m.start_time for m in members if m.start_time is not None]
    times_end = [m.end_time for m in members if m.end_time is not None]
    chosen.start_time = min(times_start) if times_start else None
    chosen.end_time = max(times_end) if times_end else None


def join_stable_dialogues(subs, fps, cfg, verify, is_cancelled=None):
    settings = cfg.grouping
    if not settings.get("enabled", True) or not settings.get("auto_apply", True) or not settings.get("stable_dialogues", True):
        return 0
    max_gap = float(settings.get("stable_gap_s", 0.5))
    max_span = float(settings.get("stable_span_s", 15))
    live = sorted((s for s in subs if not s.deleted), key=lambda s: (s.frame_start, s.frame_end))
    count = 0
    i = 0
    while i < len(live):
        if is_cancelled and is_cancelled():
            from .pipeline import ExtractionCancelled

            raise ExtractionCancelled()
        current = live[i]
        i += 1
        if current.edited or current.event_kind != "dialogue" or not norm(current.text) or len(current.text.splitlines()) > 1:
            continue
        bridge = []
        while i < len(live):
            nxt = live[i]
            if nxt.edited or nxt.zone_id != current.zone_id or nxt.event_kind != "dialogue":
                break
            if (nxt.frame_start - current.frame_end - 1) / (fps or 25) > max_gap:
                break
            if (nxt.frame_end - current.frame_start + 1) / (fps or 25) > max_span:
                break
            if _norm_fold(nxt.text) != _norm_fold(current.text):
                # An isolated OCR artifact may split a real caption. It is only
                # absorbed if the verifier reads the complete caption at its frames.
                from qiroocr.cleanup.language import script_of

                letters = [c for c in nxt.text if script_of(c) is not None]
                weak = len(letters) <= 3 and all(script_of(c) == "latin" for c in letters) and not any(c.isdigit() for c in nxt.text)
                if not weak or nxt.frame_end - nxt.frame_start >= 4:
                    break
                bridge.append(nxt)
                i += 1
                continue
            evidence = verify(current, nxt, bridge)
            if not evidence or not evidence.get("confirmed"):
                nxt.validation["gap_verified_empty"] = True
                break
            members = [current, *bridge, nxt]
            _apply_merge(members, current, evidence)
            count += len(members) - 1
            bridge = []
            i += 1
        # The bridge is not changed when verification failed or no matching
        # caption followed it; all its rows remain intact.
    return count


def _ncc(a, b) -> float:
    import numpy as np

    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.sum(a0 * b0) / denom) if denom > 1e-6 else 0.0


def _stroke_map(gray, abs_diff: bool = False):
    import cv2
    import numpy as np

    g = gray.astype(np.float32)
    diff = g - cv2.GaussianBlur(g, (0, 0), 3.5)
    return np.abs(diff) if abs_diff else np.maximum(0.0, diff)


def _visual_continuity_from_grays(grays: dict[int, "np.ndarray"], sa: list[int], gf: list[int], sb: list[int]) -> dict:
    """Tier-1 ultra-fast stroke-mask visual continuity test across ``sa``, ``gf``, ``sb``."""
    import numpy as np

    sa_ok = [f for f in sa if f in grays]
    sb_ok = [f for f in sb if f in grays]
    gf_ok = [f for f in gf if f in grays]
    if not sa_ok or not sb_ok:
        return {"verdict": "ambiguous", "reason": "missing_frames"}

    def _eval(abs_diff: bool) -> dict:
        tops = {f: _stroke_map(grays[f], abs_diff=abs_diff) for f in set(sa_ok + gf_ok + sb_ok)}
        a_med = np.median(np.stack([tops[f] for f in sa_ok]), axis=0)
        b_med = np.median(np.stack([tops[f] for f in sb_ok]), axis=0)
        ref = 0.5 * (a_med + b_med)
        ab_ncc = _ncc(a_med, b_med)
        thr = max(16.0, float(np.percentile(ref, 88)))
        mask = (a_med > thr) & (b_med > thr)
        mask_px = int(mask.sum())
        ref_energy = float(ref[mask].mean()) if mask_px > 0 else 0.0
        return {
            "tops": tops,
            "ref": ref,
            "ab_ncc": ab_ncc,
            "mask": mask,
            "mask_px": mask_px,
            "ref_energy": ref_energy,
        }

    res = _eval(abs_diff=False)
    if res["mask_px"] < 20 or res["ref_energy"] < 10.0:
        res_abs = _eval(abs_diff=True)
        if res_abs["mask_px"] >= 20 and res_abs["ref_energy"] >= 10.0:
            res = res_abs

    lumas = {f: float(grays[f].mean()) for f in set(sa_ok + gf_ok + sb_ok)}
    ep_luma = 0.5 * (float(np.mean([lumas[f] for f in sa_ok])) + float(np.mean([lumas[f] for f in sb_ok])))
    non_flash = [f for f in gf_ok if (lumas[f] - ep_luma) < 35.0]
    flash_only = bool(gf_ok) and not non_flash

    mask = res["mask"]
    ref_energy = res["ref_energy"]
    ab_ncc = res["ab_ncc"]
    rets = [float(res["tops"][f][mask].mean() / ref_energy) if (res["mask_px"] > 0 and ref_energy > 1e-3) else 0.0 for f in non_flash]
    gnccs = [_ncc(res["tops"][f], res["ref"]) for f in non_flash]
    min_ret = min(rets, default=1.0)
    min_gncc = min(gnccs, default=ab_ncc)

    if res["mask_px"] < 20 or ref_energy < 10.0 or flash_only:
        verdict = "ambiguous"
    elif ab_ncc >= 0.78 and (not non_flash or (min_ret >= 0.65 and min_gncc >= 0.60 and min_gncc >= 0.65 * ab_ncc)):
        verdict = "merge"
    elif ab_ncc < 0.45 or (non_flash and (min_ret < 0.48 or (ab_ncc >= 0.70 and min_gncc < 0.60 * ab_ncc))):
        verdict = "keep"
    else:
        verdict = "ambiguous"

    return {
        "verdict": verdict,
        "ab_ncc": round(ab_ncc, 4),
        "min_ret": round(min_ret, 4),
        "min_gncc": round(min_gncc, 4),
        "mask_px": res["mask_px"],
        "ref_energy": round(ref_energy, 2),
        "ep_luma": round(ep_luma, 2),
        "flash_frames": [f for f in gf_ok if f not in non_flash],
    }


def _union_crop_rect(left, right, zx: int, zy: int, zw: int, zh: int, pad_x: int = 8, pad_y: int = 6) -> tuple[int, int, int, int]:
    pts = [p for box in (left.boxes or []) + (right.boxes or []) for p in box]
    if not pts:
        return zx, zy, zw, zh
    xs = [p[0] + zx for p in pts]
    ys = [p[1] + zy for p in pts]
    x0 = max(zx, int(min(xs)) - pad_x)
    y0 = max(zy, int(min(ys)) - pad_y)
    x1 = min(zx + zw, int(max(xs)) + pad_x)
    y1 = min(zy + zh, int(max(ys)) + pad_y)
    return x0, y0, max(16, x1 - x0), max(16, y1 - y0)


def _sample_window(left, right, bridge: list) -> tuple[list[int], list[int], list[int]]:
    import numpy as np

    a0, a1 = left.frame_start, left.frame_end
    b0, b1 = right.frame_start, right.frame_end
    sa = sorted(set(np.linspace(max(a0, a1 - 6), a1, min(4, max(1, a1 - a0 + 1)), dtype=int).tolist()))
    sb = sorted(set(np.linspace(b0, min(b1, b0 + 6), min(4, max(1, b1 - b0 + 1)), dtype=int).tolist()))
    gf_set = set(range(a1 + 1, b0))
    for sub in bridge:
        gf_set.update(range(sub.frame_start, sub.frame_end + 1))
    gf = sorted(gf_set)
    if len(gf) > 7:
        gf = sorted(set(np.linspace(gf[0], gf[-1], 7, dtype=int).tolist()))
    return sa, gf, sb


def verify_adjacent_similar_dialogues(
    video_path: str,
    zones: list,
    by_zone: dict[str, list],
    cfg,
    pool=None,
    fps: float | None = None,
    is_cancelled=None,
    skip_checked: bool = False,
) -> int:
    """Fast visual-continuity verification pass for adjacent identical/near-identical dialogues.

    Runs a two-tier check in a single sequential read window per candidate pair:
      - Tier 1: cropped top-hat glyph-stroke correlation & stroke-mask retention (zero OCR cost).
      - Tier 2: batched ONNX OCR only when Tier 1 is visually ambiguous.
    """
    settings = getattr(cfg, "grouping", None) or {}
    if not settings.get("enabled", True) or not settings.get("auto_apply", True) or not settings.get("stable_dialogues", True):
        return 0
    if not video_path or not Path(video_path).is_file():
        return 0

    fps = float(fps or 25.0)
    stage_frames = stage_frames_for(fps)
    zone_map = {z.id: z for z in zones}

    # Quick pre-scan: avoid opening the video if there are zero unchecked candidate pairs.
    has_any_candidate = False
    for zone_id, rows in by_zone.items():
        if zone_id not in zone_map:
            continue
        live = sorted((s for s in rows if not s.deleted), key=lambda s: (s.frame_start, s.frame_end))
        idx = 0
        while idx < len(live) - 1:
            left = live[idx]
            nxt = live[idx + 1]
            cand, _ = _is_continuity_candidate(left, nxt, fps, settings, stage_frames)
            if not cand and _is_weak_bridge(nxt) and idx + 2 < len(live):
                cand, _ = _is_continuity_candidate(left, live[idx + 2], fps, settings, stage_frames)
                right = live[idx + 2]
            else:
                right = nxt
            if cand:
                if skip_checked:
                    sig = [left.frame_start, left.frame_end, _norm_fold(left.text), right.frame_start, right.frame_end, _norm_fold(right.text)]
                    if right.validation.get("continuity_checked") == sig:
                        idx += 1
                        continue
                has_any_candidate = True
                break
            idx += 1
        if has_any_candidate:
            break

    if not has_any_candidate:
        return 0

    import cv2
    from qiroocr.extraction.pipeline import ExtractionCancelled, create_ocr_pool
    from qiroocr.extraction.timeline import AvCapture, frame_bgr, frame_luma

    cap = AvCapture(video_path, is_cancelled)
    if not cap.isOpened():
        cap.release()
        return 0

    cap_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    cap_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    owns_pool = False
    total_merged = 0

    try:
        for zone_id, rows in by_zone.items():
            zone = zone_map.get(zone_id)
            if zone is None or cap_w <= 0 or cap_h <= 0:
                continue
            zx, zy, zw, zh = zone.clamped(cap_w, cap_h)
            lang = zone.effective("lang", cfg.globals) or "ch"
            live = sorted((s for s in rows if not s.deleted), key=lambda s: (s.frame_start, s.frame_end))
            i = 0
            while i < len(live):
                if is_cancelled and is_cancelled():
                    raise ExtractionCancelled()
                current = live[i]
                i += 1
                if current.edited or current.event_kind != "dialogue" or not norm(current.text) or len(current.text.splitlines()) > 1:
                    continue

                while i < len(live):
                    if is_cancelled and is_cancelled():
                        raise ExtractionCancelled()
                    nxt = live[i]
                    bridge: list = []
                    cand, same = _is_continuity_candidate(current, nxt, fps, settings, stage_frames)
                    next_step = i + 1
                    if not cand and _is_weak_bridge(nxt) and i + 1 < len(live):
                        cand2, same2 = _is_continuity_candidate(current, live[i + 1], fps, settings, stage_frames)
                        if cand2:
                            bridge = [nxt]
                            nxt = live[i + 1]
                            cand, same = cand2, same2
                            next_step = i + 2
                    if not cand:
                        break

                    sig = [current.frame_start, current.frame_end, _norm_fold(current.text),
                           nxt.frame_start, nxt.frame_end, _norm_fold(nxt.text)]
                    if skip_checked and nxt.validation.get("continuity_checked") == sig:
                        break

                    rx, ry, rw, rh = _union_crop_rect(current, nxt, zx, zy, zw, zh)
                    sa, gf, sb = _sample_window(current, nxt, bridge)
                    wanted = sorted(set(sa + gf + sb))
                    wanted_set = set(wanted)

                    grays: dict[int, object] = {}
                    zone_crops: dict[int, object] = {}
                    # Pre-decide which frames would be OCR'd if Tier 2 triggers so we decode
                    # their zone BGR crop in the same sequential read pass without re-seeking.
                    a_best = current.best_frame if current.frame_start <= current.best_frame <= current.frame_end else sa[0]
                    b_best = nxt.best_frame if nxt.frame_start <= nxt.best_frame <= nxt.frame_end else sb[-1]
                    ocr_needed = set(gf) | {a_best, sa[-1], sb[0], sb[-1], b_best}
                    all_read = sorted(wanted_set | ocr_needed)
                    all_read = [f for f in all_read if 0 <= f < len(cap.timeline.times)]
                    if not all_read:
                        break

                    cap.set(cv2.CAP_PROP_POS_FRAMES, all_read[0])
                    for cur_f in all_read:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, cur_f)
                        ok, view = cap.read_view()
                        if not ok or view is None:
                            break
                        if cur_f in wanted_set:
                            grays[cur_f] = frame_luma(view._frame, rx, ry, rx + rw, ry + rh)
                        if cur_f in ocr_needed:
                            zone_crops[cur_f] = frame_bgr(view._frame, zx, zy, zx + zw, zy + zh)

                    vis = _visual_continuity_from_grays(grays, sa, gf, sb)
                    verdict = vis["verdict"]
                    consensus_folded = ""

                    if verdict == "ambiguous":
                        if pool is None:
                            pool = create_ocr_pool(dict(cfg.globals), is_cancelled=is_cancelled)
                            owns_pool = True
                        ocr_frames = sorted(f for f in ocr_needed if f in zone_crops)
                        batch_rows = pool.batch(lang, [zone_crops[f] for f in ocr_frames]) if hasattr(pool, "batch") else [pool.get(lang).ocr(zone_crops[f])[0] for f in ocr_frames]
                        ocr_by_f = {}
                        for f_idx, r_rows in zip(ocr_frames, batch_rows):
                            t_raw = "".join(r[1][0] for r in r_rows)
                            c_min = min((r[1][1] for r in r_rows), default=0.0)
                            ocr_by_f[f_idx] = (_norm_fold(t_raw), float(c_min))

                        winner_pre = _pick_winner(current, nxt, same)
                        expected = _norm_fold(winner_pre.text)
                        flash_set = set(vis.get("flash_frames", []))

                        if gf:
                            non_flash_gf = [f for f in gf if f in ocr_by_f and f not in flash_set]
                            if non_flash_gf and all(
                                (ocr_by_f[f][0] == expected or SequenceMatcher(None, ocr_by_f[f][0], expected, autojunk=False).ratio() >= 0.80)
                                and ocr_by_f[f][1] >= 0.65
                                for f in non_flash_gf
                            ):
                                verdict = "merge"
                                consensus_folded = expected
                            elif not bridge and 1 <= len(gf) <= 5:
                                # Short flash gap check
                                end_f = sa[-1]
                                start_f = sb[0]
                                end_ok = end_f in ocr_by_f and SequenceMatcher(None, ocr_by_f[end_f][0], expected, autojunk=False).ratio() >= 0.85 and ocr_by_f[end_f][1] >= 0.80
                                start_ok = start_f in ocr_by_f and SequenceMatcher(None, ocr_by_f[start_f][0], expected, autojunk=False).ratio() >= 0.85 and ocr_by_f[start_f][1] >= 0.80
                                conflict = any(
                                    ocr_by_f[f][0] and ocr_by_f[f][1] >= 0.65 and SequenceMatcher(None, ocr_by_f[f][0], expected, autojunk=False).ratio() < 0.65
                                    for f in gf if f in ocr_by_f
                                )
                                if end_ok and start_ok and not conflict and bool(flash_set):
                                    verdict = "merge"
                                    consensus_folded = expected
                                else:
                                    verdict = "keep"
                            else:
                                verdict = "keep"
                        else:
                            # Touching/overlapping pair: confirm both sides actually read the same text.
                            a_frames = [f for f in (a_best, sa[-1]) if f in ocr_by_f]
                            b_frames = [f for f in (sb[0], sb[-1], b_best) if f in ocr_by_f]
                            a_ok = float(current.confidence or 0.0) >= 0.90 and _norm_fold(current.text) == expected or any(
                                SequenceMatcher(None, ocr_by_f[f][0], expected, autojunk=False).ratio() >= 0.85 and ocr_by_f[f][1] >= 0.80
                                for f in a_frames
                            )
                            b_ok = any(
                                SequenceMatcher(None, ocr_by_f[f][0], expected, autojunk=False).ratio() >= 0.85 and ocr_by_f[f][1] >= 0.80
                                for f in b_frames
                            )
                            if vis.get("ab_ncc", 0.0) >= 0.45 and a_ok and b_ok:
                                verdict = "merge"
                                consensus_folded = expected
                            else:
                                verdict = "keep"

                    if verdict == "merge":
                        members = [current, *bridge, nxt]
                        chosen = _pick_winner(current, nxt, same, consensus_folded=consensus_folded)
                        evidence = {
                            "confirmed": True,
                            "policy": "visual-continuity-v1" if not consensus_folded else "visual-continuity-ocr-v1",
                            "ab_ncc": vis.get("ab_ncc"),
                            "min_ret": vis.get("min_ret"),
                            "min_gncc": vis.get("min_gncc"),
                        }
                        _apply_merge(members, chosen, evidence)
                        total_merged += len(members) - 1
                        current = chosen
                        i = next_step
                    else:
                        nxt.validation["continuity_checked"] = sig
                        if gf:
                            nxt.validation["gap_verified_empty"] = True
                        break
    finally:
        cap.release()
        if owns_pool and pool is not None and hasattr(pool, "close"):
            pool.close()

    return total_merged


def verify_gap(capture, pool, zone, left, right, bridge, cfg, is_cancelled=None):
    import numpy as np
    from qiroocr.lens.crops import tighten
    from qiroocr.validation.runner import _cancel

    expected = _norm_fold(left.text)
    frames = sorted(
        set(range(left.frame_end + 1, right.frame_start))
        | {f for sub in bridge for f in range(sub.frame_start, sub.frame_end + 1)}
        | {left.frame_end, right.frame_start}
    )
    boxes = left.boxes + right.boxes
    lang = zone.effective("lang", cfg.globals) or "ch"
    crops = []
    can_crop = hasattr(capture, "read_crop")
    cap_w = int(capture.get(3) or 0) if can_crop else 0
    cap_h = int(capture.get(4) or 0) if can_crop else 0
    for frame in frames:
        _cancel(is_cancelled)
        capture.set(1, frame)
        if can_crop and cap_w > 0 and cap_h > 0:
            x, y, w, h = zone.clamped(cap_w, cap_h)
            ok, image = capture.read_crop(x, y, w, h)
        else:
            ok, raw = capture.read()
            if not ok or raw is None:
                return {"confirmed": False, "error": f"Frame {frame} unavailable"}
            x, y, w, h = zone.clamped(raw.shape[1], raw.shape[0])
            image = raw[y : y + h, x : x + w]
        if not ok or image is None:
            return {"confirmed": False, "error": f"Frame {frame} unavailable"}
        if boxes:
            image = tighten(image, boxes, 12)
        crops.append(image)

    batch_rows = pool.batch(lang, crops) if hasattr(pool, "batch") else [pool.get(lang).ocr(c)[0] for c in crops]
    evidence = []
    for frame, rows in zip(frames, batch_rows):
        text = "".join(row[1][0] for row in rows)
        confidence = min((row[1][1] for row in rows), default=0)
        matched = _norm_fold(text) == expected and confidence >= 0.70
        evidence.append({"frame": frame, "text": text, "confidence": confidence, "match": matched})

    if all(item["match"] for item in evidence):
        return {"confirmed": True, "policy": "continuous-caption-v1", "frames": evidence}

    if not bridge and len(crops) >= 3:
        import cv2

        gap_items = [item for item in evidence if left.frame_end < item["frame"] < right.frame_start]
        has_conflict = any(
            _norm_fold(item["text"])
            and item["confidence"] >= 0.65
            and SequenceMatcher(None, _norm_fold(item["text"]), expected, autojunk=False).ratio() < 0.65
            for item in gap_items
        )
        if not has_conflict:
            grays = {
                f: (cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if (c.ndim == 3 and c.shape[2] >= 3) else (c[:, :, 0] if c.ndim == 3 else c))
                for f, c in zip(frames, crops)
            }
            gap_f = [f for f in frames if left.frame_end < f < right.frame_start]
            vis = _visual_continuity_from_grays(grays, [left.frame_end], gap_f, [right.frame_start])
            if vis["verdict"] == "merge":
                return {"confirmed": True, "policy": "visual-continuity-v1", "visual": vis, "frames": evidence}

    # Brief gap (1-5 frames, <= 0.20 s) between two identical fragments caused by flash/flicker:
    # merge only if endpoints match with confidence >= 0.85, no intermediate frame reads
    # ANOTHER valid text, and there is partial continuity (>= 50% partial/exact or a strong flash brightness jump).
    gap_len = right.frame_start - left.frame_end - 1
    if not bridge and 1 <= gap_len <= 5 and len(evidence) >= 3:
        by_frame = {item["frame"]: item for item in evidence}
        end_ok = by_frame.get(left.frame_end, {}).get("match") and by_frame.get(left.frame_end, {}).get("confidence", 0) >= 0.85
        start_ok = by_frame.get(right.frame_start, {}).get("match") and by_frame.get(right.frame_start, {}).get("confidence", 0) >= 0.85
        gap_items = [item for item in evidence if left.frame_end < item["frame"] < right.frame_start]
        if end_ok and start_ok and gap_items:
            conflict = False
            near_count = 0
            for item in gap_items:
                nt = _norm_fold(item["text"])
                sim = SequenceMatcher(None, nt, expected, autojunk=False).ratio() if nt else 0.0
                if item["match"] or (nt and (nt in expected or expected in nt or sim >= 0.65)):
                    near_count += 1
                elif nt and item["confidence"] >= 0.65:
                    conflict = True
                    break
            if not conflict:
                lumas = [float(np.mean(c)) for c in crops]
                ep_luma = 0.5 * (lumas[0] + lumas[-1])
                gap_lumas = lumas[1:-1] if len(lumas) > 2 else lumas
                flash_jump = bool(gap_lumas) and (max(gap_lumas) - ep_luma) >= 35.0
                if near_count * 2 >= len(gap_items) or flash_jump:
                    return {"confirmed": True, "policy": "continuous-caption-v2", "frames": evidence}

    return {"confirmed": False, "frames": evidence}
