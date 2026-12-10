import pytest

from qiroocr.i18n import load, tr
from qiroocr.session import Session, normalize_legacy


@pytest.fixture
def legacy_session():
    return {
        "video_path": "example.mp4", "preset_id": "p", "preset_name": "Example",
        "phase": "ocr", "processing_identity": "old-processing-hash",
        "validation_identity": "old-validation-hash",
        "by_zone": {"z": [{"zone_id": "z", "zone_name": "Dialogue",
                           "style_name": "Dialogo", "frame_start": 1,
                           "frame_end": 2, "text": "idioma", "confidence": 0.9,
                           "best_frame": 1, "deleted": True, "removed_by": "residuo",
                           "flagged": "Resto de «ejemplo» al aparecer o desvanecerse",
                           "original": {"removed_by": "agrupada"}}]},
    }


def test_session_migration_and_display(legacy_session):
    session = Session.from_dict(legacy_session)
    sub = session.by_zone['z'][0]
    assert (sub.removed_by, sub.original['removed_by']) == ('fade_residue', 'grouped')
    assert sub.text == 'idioma' and sub.style_name == 'Dialogo'
    assert session.processing_identity == 'old-processing-hash'
    assert session.validation_identity == 'old-validation-hash'
    assert legacy_session['by_zone']['z'][0]['removed_by'] == 'residuo'
    try:
        load('en')
        assert tr(sub.flagged) == 'Remnant of "ejemplo" as it appears or fades'
        load('es')
        assert tr(sub.flagged) == 'Resto de «ejemplo» al aparecer o desvanecerse'
    finally:
        load('en')


@pytest.mark.parametrize(('old', 'new'), [
    ('residuo', 'fade_residue'), ('destello_sin_texto', 'textless_flash'),
    ('agrupada', 'grouped'), ('idioma', 'language'), ('creditos', 'credits'),
    ('duplicado verificado', 'verified_duplicate'),
    ('revision_idioma', 'language_review'), ('sin_texto_visual', 'no_visible_text'),
    ('revision_visual', 'visual_review'),
    ('fuera_de_estilo', 'out_of_style'), ('texto_de_escena', 'scene_text'),
])
def test_removal_mapping(old, new):
    assert normalize_legacy({'removed_by': old})['removed_by'] == new


@pytest.mark.parametrize(('old', 'new'), [
    ('revision_idioma', 'language_review'), ('sin_texto_visual', 'no_visible_text'),
    ('revision_visual', 'visual_review'),
    ('fuera_de_estilo', 'out_of_style'), ('texto_de_escena', 'scene_text'),
])
@pytest.mark.parametrize('entry', ['session', 'sub'])
@pytest.mark.parametrize('method', ['restore', 'restore_original'])
def test_review_restore_entry_points(legacy_session, old, new, entry, method):
    from qiroocr.models import ExtractedSub
    raw = legacy_session['by_zone']['z'][0]
    raw['removed_by'] = old
    raw['original']['removed_by'] = old
    sub = (Session.from_dict(legacy_session).by_zone['z'][0] if entry == 'session'
           else ExtractedSub.from_dict(raw))
    assert sub.removed_by == sub.original['removed_by'] == new
    getattr(sub, method)()
    assert sub.validation['rejection_overridden'] is True
    assert sub.validation_status == 'review'


def test_checkpoint_load_and_compound_flags(legacy_session, tmp_path):
    import json
    from qiroocr.session import load as load_session, display_flag
    from qiroocr.editor import _flag_tooltip as editor_tip, _severe_flag as editor_severe
    from qiroocr.results_panel import _flag_tooltip as results_tip, _severe_flag as results_severe
    sub = legacy_session['by_zone']['z'][0]
    sub['flagged'] = 'validación visual pendiente; límites temporales a revisar; repetición anómala de caracteres'
    path = tmp_path / 'checkpoint.json'
    path.write_text(json.dumps(legacy_session, ensure_ascii=False), encoding='utf-8')
    loaded = load_session(path).by_zone['z'][0]
    flag = loaded.flagged
    assert flag == 'visual validation pending; timing boundaries to review; abnormal character repetition'
    try:
        load('en')
        assert display_flag(flag) == editor_tip(loaded) == results_tip(loaded) == flag
        load('es')
        assert display_flag(flag) == editor_tip(loaded) == results_tip(loaded) == sub['flagged']
        loaded.flagged = 'validación visual pendiente; límites temporales a revisar'
        assert not editor_severe(loaded) and not results_severe(loaded)
    finally:
        load('en')


@pytest.mark.parametrize(('old', 'new'), [
    ('fragmento_o_ruido_visual', 'fragment_or_visual_noise'),
    ('columnas_de_creditos_mezcladas', 'mixed_credit_columns'),
])
def test_visual_review_reason_display(old, new):
    from qiroocr.session import display_flag
    from qiroocr.results_panel import _flag_tooltip
    from qiroocr.models import ExtractedSub
    raw = {'flagged': 'Descartada tras revisión visual: ' + old,
           'validation': {'manual_review': {'reason': old}}}
    sub = ExtractedSub.from_dict(raw)
    assert sub.flagged == 'Discarded after visual review: ' + new
    assert sub.validation['manual_review']['reason'] == new
    try:
        load('en')
        assert display_flag(raw['flagged']) == _flag_tooltip(sub) == sub.flagged
        load('es')
        assert display_flag(raw['flagged']) == _flag_tooltip(sub) == raw['flagged']
    finally:
        load('en')


def test_audit_reason_and_editor_snapshot():
    from qiroocr.editor import _restore, _flag_tooltip
    from qiroocr.models import ExtractedSub
    old = 'Unión comprobada con Paddle frame a frame y revisión visual del video'
    new = 'Merge checked with Paddle frame by frame and visual review of the video'
    sub = ExtractedSub.from_dict({'flagged': old})
    _restore(sub, {'removed_by': 'revision_visual', 'deleted': True})
    assert sub.removed_by == 'visual_review' and sub.deleted
    try:
        load('en')
        assert _flag_tooltip(sub) == new
        load('es')
        assert _flag_tooltip(sub) == old
    finally:
        load('en')


@pytest.mark.parametrize(('old', 'new', 'en', 'es'), [
    ('revision_idioma', 'language_review', 'OneJev finds no visual support', 'OneJev no respalda visualmente'),
    ('sin_texto_visual', 'no_visible_text', 'OneJev confirmed the absence', 'OneJev confirmó ausencia'),
    ('revision_visual', 'visual_review', 'Set aside after visual review', 'Apartada tras revisión visual'),
])
def test_removed_tooltip_languages(old, new, en, es):
    from types import SimpleNamespace
    from qiroocr.results_panel import _removed_tooltip
    try:
        for lang, expected in [('en', en), ('es', es)]:
            load(lang)
            for reason in (old, new):
                assert _removed_tooltip(SimpleNamespace(removed_by=reason)).startswith(expected)
    finally:
        load('en')
