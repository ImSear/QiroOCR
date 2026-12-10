from copy import deepcopy
import pytest
from test_speed_selective import row, Client, execute, fake_io
from qiroocr.validation.runner import selective_ids, fingerprint

FLASH={'selective':True, 'selective_mode':'flash'}

def selected(rows, settings=FLASH):
    ids=selective_ids({'z':rows}, settings)
    return [s for s in rows if id(s) in ids]

@pytest.mark.parametrize('changes', [
    {'frame_end':7}, {'text':'a b'}, {'confidence':.899}, {'event_kind':'sign'},
])
def test_independent_rules(changes):
    s=row(**changes)
    assert selected([s]) == [s]

def test_short_distinct_neighbor_and_limits():
    rows=[row(0,text='long first'),row(100,frame_end=123,text='isolated'),row(200,text='long last')]
    assert selected(rows)==[rows[1]]
    rows[1].frame_end=124
    assert selected(rows)==[]
    assert selected([row(frame_end=8,confidence=.90,text='a b c')])==[]
    assert selected([row(candidates=[{'text':'first'}, {'text':'second'}])])==[]
    assert selected([row(0,frame_end=23,text='abcdefghij'), row(100,text='abcdefghXY')])==[]

def test_flashes_from_episode():
    rows=[row(5555,frame_end=5555,text='0',confidence=.8165),row(30865,frame_end=30865,text='晋',confidence=.8047),row(30947,frame_end=30948,text='晋',confidence=.8119)]
    assert selected(rows)==rows

def test_modes_order_and_fewer_calls(fake_io):
    rows=[row(0,text='alpha long'),row(100,text='beta long',confidence=.89),row(200,text='gamma long',candidates=[{'text':'x'},{'text':'y'}]),row(300,text='delta long',confidence=.89)]
    default=Client(); execute(deepcopy(rows),{},default)
    disabled=Client(); execute(deepcopy(rows),{'selective':False,'selective_mode':'flash'},disabled)
    assert default.calls==disabled.calls
    implicit=Client(); execute(deepcopy(rows),{'selective':True},implicit)
    balanced=Client(); execute(deepcopy(rows),{'selective':True,'selective_mode':'balanced'},balanced)
    assert implicit.calls==balanced.calls
    flash=Client(); result=deepcopy(rows); execute(result,FLASH,flash)
    assert flash.calls==['beta long']*2+['delta long']*2
    assert len(flash.calls)<len(balanced.calls)
    assert [s.validation_status for s in result]==['pending','confirmed','pending','confirmed']
    assert not result[0].validation and not result[2].validation

def test_failure_only_selected(fake_io):
    rows=[row(0,text='same long'),row(100,text='same long',confidence=.5),row(200,text='same long')]
    execute(rows,{**FLASH,'on_failure':'continue'},Client(True))
    assert [s.validation_status for s in rows]==['pending','failed','pending']

def test_fingerprint_and_cli():
    from qiroocr.cli import _build_parser
    s=row()
    assert fingerprint(s,FLASH)!=fingerprint(s,{**FLASH,'selective_flash_conf':.91})
    assert fingerprint(s,FLASH)!=fingerprint(s,{'selective':True,'selective_mode':'balanced'})
    assert fingerprint(s,{'selective':False})==fingerprint(s,{'selective':False,'selective_mode':'flash','selective_flash_conf':.2})
    assert _build_parser().parse_args(['--video','x','--speed-selective-flash']).speed_selective_flash
