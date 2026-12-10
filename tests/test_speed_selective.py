from copy import deepcopy
from types import SimpleNamespace

import pytest

from qiroocr.models import ExtractedSub, Zone
from qiroocr.validation.runner import selective_ids, validate_all, fingerprint
from qiroocr.validation.client import ValidationUnavailable
from qiroocr.extraction.writer import write_srt


def row(start=0, **kw):
    d=dict(zone_id='z', zone_name='Z', style_name='Default', frame_start=start,
           frame_end=start+39, best_frame=start+20, text='abcdefgh', confidence=.99)
    d.update(kw)
    return ExtractedSub(**d)


def chosen(rows):
    ids=selective_ids({'z':rows}, {})
    return [i for i,s in enumerate(rows) if id(s) in ids]


@pytest.mark.parametrize('changes', [
    {'confidence':.96}, {'frame_end':7}, {'text':'a b'},
    {'candidates':[{'text':'one'}, {'text':'two'}]}, {'event_kind':'sign'},
])
def test_each_individual_rule(changes):
    assert chosen([row(**changes)]) == [0]
    assert chosen([row()]) == []


def test_runs_and_one_step_neighbors_by_zone():
    rows=[row(i*100, frame_end=i*100+20, text='same text') for i in range(3)]
    assert chosen(rows)==[0,1,2]
    rows=[row(0,text='abcdefgh'),row(100,text='different',confidence=.5),row(200,text='different'),row(300,text='another')]
    assert chosen(rows)==[0,1]
    assert id(row()) not in selective_ids({'z':rows}, {})


class Client:
    def __init__(self, fail=False): self.calls=[]; self.fail=fail
    def ping(self): pass
    def inspect(self, image, texts, language=None):
        self.calls.append(texts[0])
        if self.fail: raise ValidationUnavailable('fallo simulado')
        return dict(has_text=1.,text=texts[0],reading_probability=1.,kind='dialogue',kind_probability=1.)


@pytest.fixture
def fake_io(monkeypatch):
    class Capture:
        def __init__(self,*args): self.timeline=SimpleNamespace(times=list(range(1000)))
        def release(self): pass
    monkeypatch.setattr('qiroocr.extraction.timeline.AvCapture',Capture)
    monkeypatch.setattr('qiroocr.lens.crops.crop_for',lambda *a: object())
    monkeypatch.setattr('qiroocr.validation.runner.with_sign_zone',lambda video,zones,rows: zones)


def execute(rows, settings, client):
    cfg=SimpleNamespace(validation={'skip_confident':False, 'simple_samples':2, **settings},lens={})
    validate_all('fake',[Zone(id='z')],{'z':rows},cfg,client=client)


def test_requests_order_disabled_and_selective(fake_io):
    rows=[row(0,text='first long'),row(100,text='second long',confidence=.5),row(200,text='second long'),row(300,text='fourth long')]
    full=Client(); execute(deepcopy(rows),{},full)
    explicit=Client(); execute(deepcopy(rows),{'selective':False},explicit)
    selective=Client(); execute(rows,{'selective':True},selective)
    assert full.calls==explicit.calls==['first long']*2+['second long']*4+['fourth long']*2
    assert selective.calls==['first long']*2+['second long']*2
    assert len(selective.calls)<len(full.calls)
    assert rows[2].validation_status=='pending' and not rows[2].validation


def test_error_affects_only_selected(fake_io):
    rows=[row(0,text='same long'),row(100,text='same long',confidence=.5),row(200,text='same long')]
    client=Client(True)
    execute(rows,{'selective':True,'on_failure':'continue'},client)
    assert len(client.calls)==1
    assert [s.validation_status for s in rows]==['pending','failed','pending']


def test_export_equals_disabled(fake_io,tmp_path):
    original=row(); skipped=deepcopy(original)
    execute([skipped],{'selective':True},Client())
    write_srt(tmp_path/'off.srt',[original],25)
    write_srt(tmp_path/'selective.srt',[skipped],25)
    assert (tmp_path/'off.srt').read_bytes()==(tmp_path/'selective.srt').read_bytes()
    assert skipped.to_dict()==original.to_dict()


def test_fingerprint_changes_with_active_parameters():
    s=row()
    assert fingerprint(s,{})==fingerprint(s,{'selective':False})
    assert fingerprint(s,{'selective':True})!=fingerprint(s,{'selective':True,'selective_conf':.99})


def test_session_mixed_pending_and_roundtrip(tmp_path):
    from qiroocr.config import AppConfig
    from qiroocr.models import Preset
    from qiroocr.session import Session, SessionSaver, PHASE_VALIDATED
    cfg=AppConfig(); cfg.validation.update(selective=True, skip_confident=False)
    untouched=row(0,text='same long')
    consulted=row(100,text='same long',confidence=.5,validation_status='confirmed')
    saver=SessionSaver('fake.mp4',Preset(name='x'),cfg,Session(path=tmp_path/'session.json'))
    saver.on_phase(PHASE_VALIDATED,SimpleNamespace(fps=25,width=100,height=100,num_frames=200),{'z':[untouched,consulted]})
    assert PHASE_VALIDATED in saver.session.completed_phases
    loaded=Session.from_dict(saver.session.to_dict())
    assert loaded.by_zone['z'][0].validation_status=='pending'
    assert loaded.by_zone['z'][0].text==untouched.text


def test_boundary_rule_thresholds():
    assert chosen([row(confidence=.97)])==[]
    assert chosen([row(frame_end=8)])==[]
    assert chosen([row(text='a b c')])==[]
    assert chosen([row(candidates=[{'text':'same'},{'text':'same'}])])==[]
