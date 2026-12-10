"""Compare visible language decisions with candidate scripts, without guessing words."""
from qiroocr.cleanup.language import script_of

LANGUAGES = {
    'chinese': 'Legible Chinese text; simplified or traditional Chinese characters',
    'english': 'Legible English text using the Latin alphabet, including English names',
    'mixed': 'Both Chinese and English text are visibly present',
    'other': 'Legible text in another language, or letters whose language cannot be identified',
    'neutral': 'Only legible numbers or punctuation; language cannot be inferred',
    'empty': 'No legible text is visible',
}

_EXPECTED_BY_MODE = {
    'ch': {'chinese', 'mixed', 'neutral'},
    'chinese_cht': {'chinese', 'mixed', 'neutral'},
    'en': {'english', 'mixed', 'neutral'},
    'es': {'spanish', 'english', 'mixed', 'neutral'},
    'es_en': {'spanish', 'english', 'mixed', 'neutral'},
    'latin': {'spanish', 'english', 'mixed', 'neutral'},
    'fr': {'spanish', 'english', 'mixed', 'neutral'},
    'german': {'spanish', 'english', 'mixed', 'neutral'},
    'it': {'spanish', 'english', 'mixed', 'neutral'},
    'pt': {'spanish', 'english', 'mixed', 'neutral'},
    'zh_es': {'chinese', 'spanish', 'english', 'mixed', 'neutral'},
    'zh_en': {'chinese', 'english', 'spanish', 'mixed', 'neutral'},
}

_COMPATIBLE_SCRIPTS = {
    'chinese': {'cjk'},
    'english': {'latin'},
    'spanish': {'latin'},
    'mixed': {'cjk', 'latin'},
    'neutral': set(),
}


def language_issue(text, decisions, cfg):
    if not cfg.get('language_check', False):
        return ''
    scripts = {script_of(c) for c in text} - {None}
    mode = str(cfg.get('expected_languages') or cfg.get('lang') or 'zh_en').strip().lower()
    expected = _EXPECTED_BY_MODE.get(mode, {'chinese', 'english', 'spanish', 'mixed', 'neutral'})
    asked = [d for d in decisions if d.get('language_asked', True)]
    if not asked:
        return 'visible language unconfirmed'
    for d in asked:
        language = d.get('language')
        if not language or d.get('language_probability', 0) < cfg.get('language_threshold', .9):
            return 'visible language unconfirmed'
        if language not in expected:
            return 'visible language does not match expected'
        # A script mismatch is evidence against an OCR candidate, not against the
        # existence of the visible subtitle. Never delete based on language alone.
        compatible = _COMPATIBLE_SCRIPTS.get(language)
        if compatible is None or not (scripts <= compatible):
            return 'OCR script does not match visible language'
    return ''
