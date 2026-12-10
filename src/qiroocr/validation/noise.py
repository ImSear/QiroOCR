"""Conservative visual rejection; text shape alone never deletes an event."""
import re
from collections import Counter

_PROMO_NOISE_RE = re.compile(
    r"扫描二维码|关注官方|微信公众号|全网独播|仅供参考|本故事纯属虚构|"
    r"版权声明|独家热播|抢先看|小红书|首席内容合作平台|营销推广|出品人|总制片人|联合出品|"
    r"每周[一二三四五六日天].*更新|VIP抢先看"
)
_DLG_PUNCT_RE = re.compile(r"[，。？！、；：,.?!]")


def suspicious_text(text):
    chars=''.join(text.split())
    return len(chars)>=4 and Counter(chars).most_common(1)[0][1]/len(chars)>=.65


def _is_latin_expected(cfg) -> bool:
    mode = str((cfg or {}).get('expected_languages') or (cfg or {}).get('lang') or 'zh_en').strip().lower()
    if mode in ('es', 'es_en', 'en', 'latin', 'fr', 'german', 'de', 'it', 'pt', 'spanish'):
        return True
    zone_lang = str((cfg or {}).get('lang') or '').strip().lower()
    return zone_lang in ('es', 'en', 'fr', 'german', 'de', 'it', 'pt', 'latin', 'spanish')


def quarantine_visual_noise(sub, decisions, cfg):
    """Hold tiny OCR artifacts with negative visual evidence, for manual recovery."""
    if not cfg.get('language_check',False) or not cfg.get('quarantine_noise',True):return False
    if sub.edited or sub.deleted or sub.validation.get('rejection_overridden'):return False
    from qiroocr.cleanup.language import has_spanish_markers, script_of
    letters=[c for c in sub.text if script_of(c) is not None]
    latin_expected = _is_latin_expected(cfg) or has_spanish_markers(sub.text)
    tiny_latin=(not latin_expected) and 0<len(letters)<=3 and all(script_of(c)=='latin' for c in letters)
    only_symbols=not letters and not any(c.isdigit() for c in sub.text)
    if not (tiny_latin or only_symbols) or sub.frame_end-sub.frame_start>=4:return False
    frames={d.get('frame') for d in decisions if d.get('frame') is not None}
    if len(frames)<3:return False
    if not all(d.get('has_text',1)<=.35 and d.get('kind')=='empty' and d.get('kind_probability',0)>=.75 for d in decisions):return False
    if len({d.get('frame') for d in decisions if d.get('frame') is not None and d.get('has_text',1)<=.1})<2:return False
    if not sub.original:sub.original=sub.snapshot()
    sub.validation['rejection']={'reason':'weak_latin_or_symbols_without_visual_support','frames':sorted(frames),'policy':'language-quarantine-v1'}
    sub.discard('language_review')
    sub.validation_status='quarantined'
    sub.flagged='Set aside from export: stray symbol or letter without visual support; restorable'
    return True


def reject_empty(sub,decisions,cfg):
    if sub.edited or sub.deleted or sub.validation.get('rejection_overridden') or not cfg.get('reject_empty',True):return False
    frames={d.get('frame') for d in decisions if d.get('frame') is not None}
    if len(frames)<2:return False
    if not all(d.get('has_text',1)<=.1 and d.get('kind')=='empty' and d.get('kind_probability',0)>=.95 and not d.get('text') for d in decisions):return False
    if not sub.original:sub.original=sub.snapshot()
    sub.validation['rejection']={'reason':'no_visible_text','frames':sorted(frames),'policy':'empty-consensus-v1'}
    sub.discard('no_visible_text')
    sub.validation_status='rejected'
    sub.flagged='Discarded: visual validator sees no text across multiple frames'
    return True


def reject_flash(sub,decisions,cfg):
    """Discard 1-2 frame flashes (symbols, isolated digits, artifacts) without real dialogue text.

    Restorable in the editor.
    """
    if sub.edited or sub.deleted or sub.validation.get('rejection_overridden') or not cfg.get('reject_flash',True):return False
    dur = sub.frame_end - sub.frame_start + 1
    if dur > int(cfg.get('flash_max_frames',2)) or not decisions:return False

    from qiroocr.cleanup.language import has_spanish_markers, script_of
    chars = ''.join((sub.text or '').split())
    letters = [c for c in chars if script_of(c) is not None]
    digits = [c for c in chars if c.isdigit()]
    only_symbols = bool(chars) and not letters and not digits
    tiny_digits = bool(chars) and digits and not letters and len(chars) <= 3
    latin_expected = _is_latin_expected(cfg) or has_spanish_markers(chars)
    tiny_latin = (not latin_expected) and 0 < len(letters) <= 3 and all(script_of(c) == 'latin' for c in letters)
    # When noise quarantine is explicitly disabled, do not bypass it via reject_flash on tiny Latin/symbol artifacts.
    if cfg.get('language_check', False) and cfg.get('quarantine_noise') is False and (tiny_latin or only_symbols):
        return False
    mixed_symbol_tiny = (
        0 < len(letters) <= 1 and len(chars) <= 3
        and len(chars) > len(letters) + len(digits)
        and float(sub.confidence or 0.0) < 0.90
        and not (has_spanish_markers(chars) and float(sub.confidence or 0.0) >= 0.75)
    )
    if (only_symbols or tiny_digits or mixed_symbol_tiny) and dur <= 2:
        has_strong_dialogue = any(
            d.get('kind') == 'dialogue' and d.get('has_text', 0) >= 0.75
            for d in decisions
        )
        all_low = all(d.get('has_text', 1) <= 0.60 for d in decisions)
        no_confident_dlg = not any(
            d.get('kind') == 'dialogue' and d.get('kind_probability', 0) >= 0.70
            for d in decisions
        )
        if (only_symbols and len(chars) <= 3 and dur == 1 and not has_strong_dialogue) or (all_low and no_confident_dlg):
            if not sub.original:sub.original=sub.snapshot()
            sub.validation['rejection']={
                'reason':'flash_symbol_or_digit_spark',
                'frames':sorted({d.get('frame') for d in decisions if d.get('frame') is not None}),
                'policy':'flash-symbol-v1',
            }
            sub.discard('textless_flash')
            sub.validation_status='rejected'
            sub.flagged='Discarded: stray symbol or digit flash; restorable'
            return True

    limit=float(cfg.get('flash_has_text',.35))
    # All low presence, majority 'empty', and zero 'dialogue' (an isolated 'sign' sample does not keep a flash).
    if not all(d.get('has_text',1)<=limit for d in decisions) or any(d.get('kind')=='dialogue' for d in decisions):return False
    if sum(d.get('kind')=='empty' for d in decisions)*2<=len(decisions):return False
    if not sub.original:sub.original=sub.snapshot()
    sub.validation['rejection']={'reason':'flash_without_visual_text','frames':sorted({d.get('frame') for d in decisions if d.get('frame') is not None}),'policy':'flash-v2'}
    sub.discard('textless_flash')
    sub.validation_status='rejected'
    sub.flagged='Discarded: 1-2 frame flash without visible text; restorable'
    return True


def reject_visual_non_dialogue(sub, decisions, cfg):
    """Reversibly discard scene text or labels without dialogue support."""
    if sub.edited or sub.deleted or sub.validation.get('rejection_overridden'):
        return False
    if not cfg.get('reject_scene_noise', True) or sub.event_kind != 'dialogue':
        return False
    chars = ''.join((sub.text or '').split())
    if _PROMO_NOISE_RE.search(chars):
        if not sub.original:
            sub.original = sub.snapshot()
        frames = sorted({d.get('frame') for d in decisions if d.get('frame') is not None})
        sub.validation['rejection'] = {'reason': 'logo_or_promo_banner', 'frames': frames, 'policy': 'scene-noise-v2'}
        sub.discard('scene_text')
        sub.validation_status = 'rejected'
        sub.flagged = 'Discarded: logo or promotional banner; restorable'
        return True
    frames = sorted({d.get('frame') for d in decisions if d.get('frame') is not None})
    if len(frames) < 2:
        return False
    if any(d.get('kind') == 'dialogue' for d in decisions):
        return False
    presence = float(cfg.get('presence_threshold', 0.5))
    dur = sub.frame_end - sub.frame_start + 1
    if len(chars) >= 2 and all(not d.get('text') for d in decisions) and all(d.get('has_text', 1) < presence for d in decisions):
        if not sub.original:
            sub.original = sub.snapshot()
        sub.validation['rejection'] = {'reason': 'non_dialogue_empty_reading', 'frames': frames, 'policy': 'scene-noise-v1'}
        sub.discard('no_visible_text')
        sub.validation_status = 'rejected'
        sub.flagged = 'Discarded: no reading or dialogue presence; restorable'
        return True
    if (
        len(chars) >= 2
        and (bool(sub.validation.get('zone_outlier')) or float(sub.confidence or 0.0) < 0.92 or dur <= 4)
        and all(d.get('has_text', 1) < presence for d in decisions)
        and all(d.get('reading_probability', 0) < 0.85 for d in decisions)
    ):
        if not sub.original:
            sub.original = sub.snapshot()
        sub.validation['rejection'] = {'reason': 'low_presence_non_dialogue', 'frames': frames, 'policy': 'scene-noise-v1'}
        sub.discard('scene_text')
        sub.validation_status = 'rejected'
        sub.flagged = 'Discarded: label or visual noise without sufficient dialogue presence; restorable'
        return True
    if bool(sub.validation.get('zone_outlier')) and dur <= 4 and all(d.get('kind') == 'sign' for d in decisions) and all(d.get('has_text', 1) < 0.65 for d in decisions):
        if not sub.original:
            sub.original = sub.snapshot()
        sub.validation['rejection'] = {'reason': 'outlier_flash_sign', 'frames': frames, 'policy': 'scene-noise-v1'}
        sub.discard('scene_text')
        sub.validation_status = 'rejected'
        sub.flagged = 'Discarded: off-baseline sign flash; restorable'
        return True
    return False


def stage_lens_candidate(sub,text):
    """Keep a remote response as a proposal until local visual consensus accepts it."""
    sub.lens_text=text
    if text==sub.text:return False
    if not sub.original:sub.original=sub.snapshot()
    sub.candidates.append({'text':text,'frame':sub.best_frame,'confidence':0,'source':'lens'})
    sub.validation['lens_proposal']=text
    sub.validation.pop('fingerprint',None)
    sub.validation_status='pending'
    sub.flagged='Lens proposal pending visual validation'
    return True
