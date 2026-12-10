import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import json
import numpy as np
import pytest
from qiroocr.extraction.paddle_runner import normalize_output
from qiroocr.extraction.ocr_types import PredictedFrames
from qiroocr.extraction.postprocess import merge_similar
from qiroocr.extraction.signs import SignTracker, sign_zone
from qiroocr.extraction.timeline import Timeline
from qiroocr.extraction.writer import write_ass, write_srt
from qiroocr.models import ExtractedSub, Zone
from qiroocr.session import Session,PHASE_VALIDATING
from qiroocr.validation.runner import apply_decisions
from qiroocr.validation.duplicates import remove_duplicates
from qiroocr.validation.client import OneJevClient,ValidationUnavailable

BOX=[[10,10],[30,10],[30,30],[10,30]]


def sub(**over):
    values=dict(zone_id="z",zone_name="Z",style_name="Default",frame_start=10,frame_end=20,
                text="中文",confidence=.99,best_frame=15,boxes=[BOX])
    values.update(over)
    return ExtractedSub(**values)


def decision(text="中文",prob=.999):
    return dict(has_text=prob,text=text,reading_probability=prob,kind="dialogue",kind_probability=prob)


def test_normalize_both_versions():
    old=[[[BOX,("中文",.99)]]]
    modern=[dict(rec_polys=np.array([BOX]),rec_texts=["中文"],rec_scores=[.99])]
    assert normalize_output(old)==normalize_output(modern)
    assert PredictedFrames(0,modern,.7).text=="中文"


@pytest.mark.parametrize("raw",[None,[],[None],{"rec_texts":[],"rec_scores":[],"rec_polys":[]}])
def test_empty_ocr(raw):
    assert normalize_output(raw)==[[]]


def test_invalid_ocr_is_not_silently_truncated():
    with pytest.raises(ValueError):
        normalize_output({"rec_texts":["字"],"rec_scores":[],"rec_polys":[BOX]})


def test_repeated_phrase_at_different_times_survives():
    assert len(merge_similar([sub(),sub(frame_start=200,frame_end=210)]))==2


def test_merge_keeps_original_and_alternatives():
    # "中文啊" lasts 7 frames (a flash of the same line); >=0.4 s would be another stage and stay split.
    a,b=sub(),sub(frame_start=21,frame_end=27,text="中文啊",candidates=[{"text":"中文啊","frame":23,"confidence":.99}])
    result=merge_similar([a,b],.5)
    assert len(result)==1 and result[0].original["frame_end"]==20
    assert result[0].validation["merge_members"][0]["text"]=="中文啊"


def test_visual_consensus_can_only_select_real_candidate():
    s=sub(candidates=[{"text":"中问","frame":15,"confidence":.98}])
    apply_decisions(s,[decision("中问")]*3,{"auto_correct":True})
    assert s.text=="中问" and s.source=="onejev"
    s=sub()
    apply_decisions(s,[decision("inventado")]*3,{"auto_correct":True})
    assert s.text=="中文" and s.validation_status=="review"


def test_low_probability_does_not_delete_or_rewrite():
    s=sub()
    apply_decisions(s,[decision("",.01)]*3,{"auto_correct":True})
    assert not s.deleted and s.text=="中文" and s.validation_status=="review"


def test_manual_edits_are_preserved():
    s=sub(candidates=[{"text":"替代","frame":15,"confidence":.99}])
    s.set_manual("manual")
    apply_decisions(s,[decision("替代")]*3,{"auto_correct":True})
    assert s.text=="manual" and s.edited


def empty_decision(frame):
    return dict(has_text=.02,text='',reading_probability=.99,kind='empty',kind_probability=.99,frame=frame)


def test_visual_empty_consensus_is_reversible():
    s=sub()
    apply_decisions(s,[empty_decision(10),empty_decision(12)],{})
    assert s.deleted and s.removed_by=='no_visible_text' and s.validation_status=='rejected'
    s.restore_original()
    assert not s.deleted and s.text=='中文'
    apply_decisions(s,[empty_decision(10),empty_decision(12)],{})
    assert not s.deleted # explicit restoration overrides the automatic decision


def test_no_text_requires_distinct_frames_and_protects_manual():
    for s,answers in [(sub(),[empty_decision(10)]*3),(sub(edited=True),[empty_decision(10),empty_decision(12)]),(sub(),[empty_decision(10),decision('中文')])]:
        apply_decisions(s,answers,{})
        assert not s.deleted


def test_lens_response_remains_candidate_until_visual_confirmation():
    from qiroocr.validation.noise import stage_lens_candidate
    s=sub();assert stage_lens_candidate(s,'2')
    assert s.text=='中文' and s.source=='paddle' and s.lens_text=='2'
    apply_decisions(s,[dict(decision('2'),has_text=.3)]*3,{})
    assert s.text=='中文' and not s.deleted
    apply_decisions(s,[decision('2')]*3,{})
    assert s.text=='2' and s.source=='lens' and s.validation_status=='confirmed'


def test_duplicate_is_reversible_and_spatial():
    z=Zone(id="z",x=0,y=0,w=100,h=100)
    a,b=sub(),sub()
    remove_duplicates([a,b],[z])
    assert b.deleted
    b.restore_original()
    assert not b.deleted
    far=sub(boxes=[[[p[0]+100,p[1]] for p in BOX]])
    remove_duplicates([a,far],[z])
    assert not far.deleted


def test_simultaneous_and_repeated_signs():
    tracker=SignTracker({"min_confidence":.75,"track_gap_frames":2})
    far=[[p[0]+100,p[1]] for p in BOX]
    tracker.process(0,[[BOX,("牌",.99)],[far,("牌",.99)]],[])
    tracker.process(1,[[BOX,("牌",.99)],[far,("牌",.99)]],[])
    tracker.process(10,[[BOX,("牌",.99)]],[])
    assert len(tracker.subs)==3 and tracker.subs[0].frame_end==1


def test_sign_does_not_duplicate_dialogue_geometry():
    tracker=SignTracker({})
    tracker.process(0,[[BOX,("字",.99)]],[(10,10,30,30)])
    assert tracker.subs==[]


def test_vfr_timestamp_export(tmp_path):
    s=sub(frame_start=1,frame_end=2)
    t=Timeline([0,.041,.103],.170,25,1,True)
    t.apply(s)
    write_srt(tmp_path/"x.srt",[s],25)
    assert "00:00:00,041 --> 00:00:00,170" in (tmp_path/"x.srt").read_text()


def test_positioned_ass_and_plain_srt(tmp_path):
    s=sub(event_kind="sign",position=[10,10],track=[{"frame":10,"x":10,"y":10},{"frame":15,"x":20,"y":10}])
    write_ass(tmp_path/"x.ass",[s],[sign_zone(1920,800)],25,1920,800,sign_format="exact")
    write_srt(tmp_path/"x.srt",[s],25)
    ass=(tmp_path/"x.ass").read_text(encoding="utf-8-sig")
    assert r"\pos(10.00,10.00)" in ass and r"\pos(20.00,10.00)" in ass
    assert "pos(" not in (tmp_path/"x.srt").read_text()


def test_old_session_and_interrupted_validation_roundtrip():
    s=sub(event_kind="sign",position=[10,10],validation={"decisions":[decision()]},original=sub().snapshot())
    session=Session(phase=PHASE_VALIDATING,by_zone={"z":[s]})
    recovered=Session.from_dict(session.to_dict())
    assert recovered.can_resume() and recovered.by_zone["z"][0].validation==s.validation
    old=ExtractedSub.from_dict({"text":"旧"})
    assert old.validation_status=="pending" and old.event_kind=="dialogue"


def test_remote_validation_is_rejected():
    with pytest.raises(ValidationUnavailable): OneJevClient({"url":"https://example.com"})


def test_invalid_probabilities_rejected(monkeypatch,tmp_path):
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return json.dumps({"answers":{"has_text":{"noul":float("nan")},"reading":{"probabilities":{"c0":1,"none":0}},"kind":{"probabilities":{"dialogue":1,"sign":0,"empty":0}}}}).encode()
    monkeypatch.setattr("urllib.request.urlopen",lambda *a,**k:Response())
    client=OneJevClient({"cache_dir":str(tmp_path)})
    client.model="OneJev-4B-Q8_0"
    with pytest.raises(ValidationUnavailable): client.inspect(np.zeros((20,20,3),np.uint8),["字"])


def test_partial_sign_and_motion_stay_one_track():
    tracker=SignTracker({})
    tracker.process(0,[[BOX,("中文",.99)]],[])
    for frame in range(1,5):
        moved=[[p[0]+frame*8,p[1]] for p in BOX]
        tracker.process(frame,[[moved,("中文",.99)]],[])
    tracker.process(5,[[[[45,10],[50,10],[50,30],[45,30]],("文",.999)]],[])
    assert len(tracker.subs)==1 and tracker.subs[0].text=="中文"
    assert tracker.subs[0].frame_end==5


def test_gpu_requested_cannot_fall_back(monkeypatch):
    from types import SimpleNamespace
    from qiroocr.extraction.paddle_runner import diagnose
    monkeypatch.setitem(sys.modules,"paddle",SimpleNamespace(is_compiled_with_cuda=lambda:False))
    with pytest.raises(RuntimeError,match="GPU requested"):diagnose("gpu")


def test_paddle_cancellation_releases_worker():
    from qiroocr.extraction.paddle_runner import OcrPool
    from qiroocr.extraction.pipeline import ExtractionCancelled
    pool=OcrPool("gpu",is_cancelled=lambda:True)
    closed=[]
    pool.close=lambda:closed.append(True)
    with pytest.raises(ExtractionCancelled):pool._response()
    assert closed


def test_onejev_wait_can_be_cancelled(monkeypatch,tmp_path):
    import threading,time
    from qiroocr.extraction.pipeline import ExtractionCancelled
    finished=threading.Event()
    def slow(*args,**kwargs):
        finished.wait(.5)
        raise OSError("cancelled test")
    monkeypatch.setattr("urllib.request.urlopen",slow)
    client=OneJevClient({"cache_dir":str(tmp_path)},is_cancelled=lambda:True)
    try:
        began=time.monotonic()
        with pytest.raises(ExtractionCancelled):client.inspect(np.zeros((20,20,3),np.uint8),["字"])
        assert time.monotonic()-began<.3
    finally:finished.set()


def test_recovery_rejects_changed_video_or_ocr(tmp_path):
    from qiroocr.config import AppConfig
    from qiroocr.session import SessionSaver
    from qiroocr.models import Preset
    cfg=AppConfig.load(tmp_path/"cfg.json")
    video=tmp_path/"video.mp4";video.write_bytes(b"old")
    preset=Preset(id="p")
    saver=SessionSaver(str(video),preset,cfg)
    saver.session.phase=PHASE_VALIDATING;saver.session.by_zone={"z":[sub()]}
    video.write_bytes(b"different")
    with pytest.raises(ValueError,match="changed"):SessionSaver(str(video),preset,cfg,session=saver.session)


def test_real_vfr_seeks_use_pts(tmp_path):
    import av
    from fractions import Fraction
    from qiroocr.extraction.timeline import AvCapture
    path=tmp_path/"vfr.mp4"
    with av.open(str(path),"w") as container:
        stream=container.add_stream("mpeg4",rate=25)
        stream.width=64;stream.height=32;stream.pix_fmt="yuv420p"
        stream.time_base=Fraction(1,1000);stream.codec_context.time_base=Fraction(1,1000)
        for i,pts in enumerate([0,40,100,180]):
            frame=av.VideoFrame.from_ndarray(np.full((32,64,3),i*40,np.uint8),format="bgr24")
            frame.pts=pts;frame.time_base=Fraction(1,1000)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    capture=AvCapture(str(path))
    try:
        assert capture.timeline.variable
        assert capture.timeline.times==pytest.approx([0,.04,.1,.18])
        for index in [3,1,0,2]:
            capture.set(1,index);ok,image=capture.read()
            assert ok and abs(image.mean()-index*40)<5
    finally:capture.release()


def test_vfr_motion_ass_uses_track_pts_and_unique_style(tmp_path):
    s=sub(event_kind="sign",position=[10,10],frame_start=0,frame_end=2,
          track=[{"frame":0,"x":10,"y":10},{"frame":2,"x":30,"y":10}])
    Timeline([0,.041,.103],.170,25,1,True).apply(s)
    path=tmp_path/"sign.ass"
    write_ass(path,[s],[sign_zone(1920,800)],25,1920,800,sign_format="exact")
    text=path.read_text(encoding="utf-8-sig")
    assert text.count("Style: Signs,")==1
    # ass_boundary shifts frame > 0 by half a frame (-0.5/fps = -0.02 s) relative to track PTS.
    assert "0:00:00.08" in text and "0:00:00.15" in text
    path_vfr=tmp_path/"sign_vfr.ass"
    write_ass(path_vfr,[s],[sign_zone(1920,800)],25,1920,800,sign_format="exact",times=[0,.041,.103])
    text_vfr=path_vfr.read_text(encoding="utf-8-sig")
    assert "0:00:00.07" in text_vfr and "0:00:00.17" in text_vfr


def test_ranges_keep_millisecond_precision():
    from qiroocr.models import normalize_ranges
    assert normalize_ranges([{"start":"00:05:49.620","end":"00:05:52.980"}])==[("00:05:49.620","00:05:52.980")]


def test_track_outside_refined_interval_is_still_exported(tmp_path):
    s=sub(event_kind="sign",position=[10,10],track=[{"frame":30,"x":20,"y":20}])
    path=tmp_path/"x.ass";write_ass(path,[s],[sign_zone(100,100)],25,100,100,sign_format="exact")
    text=path.read_text(encoding="utf-8-sig")
    assert text.count("Dialogue:")==1 and r"\pos(10.00,10.00)" in text


def test_vertical_sign_layout_and_export(tmp_path):
    tracker=SignTracker({})
    box=[[10,10],[30,10],[30,100],[10,100]]
    tracker.process(0,[[box,("中文",.99)]],[])
    s=tracker.subs[0]
    assert s.writing_mode=="vertical"
    path=tmp_path/"x.ass";write_ass(path,[s],[sign_zone(100,150)],25,100,150,sign_format="exact")
    assert "中\\N文" in path.read_text(encoding="utf-8-sig")


def test_failed_validation_finish_keeps_resume(tmp_path):
    from qiroocr.config import AppConfig
    from qiroocr.session import SessionSaver,PHASE_VALIDATED
    from qiroocr.models import Preset
    from qiroocr.extraction.pipeline import VideoInfo
    from qiroocr.extraction.runner import ExtractionResult
    cfg=AppConfig.load(tmp_path/"cfg.json");saver=SessionSaver("missing.mp4",Preset(),cfg)
    saver.session.path=tmp_path/"session.json"
    s=sub(validation_status="failed")
    info=VideoInfo("missing.mp4",25,100,100,50)
    saver.on_phase(PHASE_VALIDATED,info,{"z":[s]})
    saver.finish(ExtractionResult(info,{"z":[s]}))
    assert saver.session.can_resume() and PHASE_VALIDATED not in saver.session.completed_phases


def test_resumed_cleanup_runs_newly_enabled_validation(monkeypatch,tmp_path):
    from qiroocr.config import AppConfig
    from qiroocr.session import SessionSaver,PHASE_CLEANUP,PHASE_MERGED
    from qiroocr.models import Preset
    from qiroocr.extraction.pipeline import VideoInfo
    from qiroocr.extraction.runner import run_extraction
    from qiroocr.validation.runner import fingerprint
    cfg=AppConfig.load(tmp_path/"cfg.json");cfg.lens["enabled"]=False;cfg.cleanup["enabled"]=False;cfg.grouping["enabled"]=False
    preset=Preset(zones=[Zone(id="z",w=100,h=100)])
    session=Session(phase=PHASE_CLEANUP,completed_phases=[PHASE_MERGED,PHASE_CLEANUP],by_zone={"z":[sub()]})
    saver=SessionSaver("missing.mp4",preset,cfg,session=session);saver.session.path=tmp_path/"session.json"
    calls=[]
    monkeypatch.setattr("qiroocr.extraction.pipeline.probe",lambda *a:VideoInfo("missing.mp4",25,100,100,50))
    monkeypatch.setattr("qiroocr.extraction.runner.extract",lambda *a,**k:pytest.fail("OCR must not run again"))
    monkeypatch.setattr("qiroocr.validation.runner.refine_boundaries",lambda *a,**k:calls.append("temporal"))
    def validate(*args,**kwargs):
        calls.append("validation")
        for s in args[2]["z"]:s.validation_status="confirmed";s.validation["fingerprint"]=fingerprint(s,cfg.validation)
    monkeypatch.setattr("qiroocr.validation.runner.validate_all",validate)
    run_extraction("missing.mp4",preset,cfg,saver=saver)
    assert calls==["temporal","validation"]


def test_corrupt_cache_is_replaced(monkeypatch,tmp_path):
    count=[]
    response={"answers":{"has_text":{"noul":.99},"reading":{"probabilities":{"c0":.99,"none":.01}},"kind":{"probabilities":{"dialogue":.99,"sign":.005,"empty":.005}}}}
    response['answers']['language']={'probabilities':{'chinese':.99,'english':.002,'mixed':.002,'other':.002,'neutral':.002,'empty':.002}}
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps(response).encode()
    def fetch(*a,**k):count.append(1);return Response()
    monkeypatch.setattr("urllib.request.urlopen",fetch)
    client=OneJevClient({"cache_dir":str(tmp_path)});client.model="OneJev-4B-Q8_0"
    image=np.zeros((20,20,3),np.uint8)
    client.inspect(image,["字"])
    next(tmp_path.glob("*.json")).write_text("{",encoding="utf-8")
    assert client.inspect(image,["字"])["text"]=="字" and len(count)==2


@pytest.mark.parametrize('text,visible,mode,confirmed',[
    ('中文','chinese','zh_en',True),
    ('Hello world','english','zh_en',True),
    ('中文 Hello','mixed','zh_en',True),
    ('123','neutral','zh_en',True),
    ('F','chinese','zh_en',False),
    ('中文','english','zh_en',False),
    ('Hello','english','ch',False),
    ('中文','chinese','en',False),
    ('日本語','other','zh_en',False),
])
def test_visible_language_is_checked_without_deleting(text,visible,mode,confirmed):
    s=sub(text=text)
    answers=[dict(decision(text),language=visible,language_probability=.99,frame=f) for f in (10,12)]
    apply_decisions(s,answers,{'language_check':True,'expected_languages':mode})
    assert (s.validation_status=='confirmed')==confirmed
    assert s.text==text and not s.deleted
    assert bool(s.validation['language']['issue']) != confirmed


def test_uncertain_language_cannot_overwrite_original():
    s=sub(candidates=[{'text':'Hello','frame':15,'confidence':.99}])
    answers=[dict(decision('Hello'),language='english',language_probability=.6,frame=f) for f in (10,12)]
    apply_decisions(s,answers,{'language_check':True})
    assert s.text=='中文' and s.validation_status=='review' and not s.deleted


def test_language_policy_invalidates_previous_fingerprint():
    from qiroocr.validation.runner import fingerprint
    s=sub()
    assert fingerprint(s,{'language_check':False}) != fingerprint(s,{'language_check':True})
    assert fingerprint(s,{'expected_languages':'ch'}) != fingerprint(s,{'expected_languages':'en'})


@pytest.mark.parametrize('text',['[]','[ab]','F','T','U'])
def test_tiny_artifacts_with_visual_absence_are_recoverable(text):
    from qiroocr.extraction.writer import exportable
    s=sub(text=text,frame_end=10,best_frame=10)
    answers=[dict(empty_decision(f),kind_probability=.82,language='empty',language_probability=.8) for f in (9,10,11)]
    apply_decisions(s,answers,{'language_check':True})
    assert s.deleted and s.validation_status=='quarantined' and exportable([s])==[]
    saved=ExtractedSub.from_dict(s.to_dict())
    saved.restore()
    apply_decisions(saved,answers,{'language_check':True})
    assert not saved.deleted and exportable([saved])==[saved]


@pytest.mark.parametrize('text',['I','OK','123','啊'])
def test_brief_real_text_is_not_quarantined(text):
    s=sub(text=text,frame_end=10,best_frame=10)
    language='neutral' if text=='123' else ('chinese' if text=='啊' else 'english')
    answers=[dict(decision(text),language=language,language_probability=.99,frame=f) for f in (9,10,11)]
    apply_decisions(s,answers,{'language_check':True})
    assert not s.deleted and s.validation_status=='confirmed'


def test_uncorroborated_artifact_is_not_quarantined():
    s=sub(text='F',frame_end=10,best_frame=10)
    answers=[dict(empty_decision(f),kind_probability=.82,language='empty',language_probability=.8) for f in (9,10,11)]
    answers[1]['has_text']=.8
    apply_decisions(s,answers,{'language_check':True})
    assert not s.deleted
    answers[1]['has_text']=.05
    apply_decisions(s,answers,{'language_check':True,'quarantine_noise':False})
    assert not s.deleted


def test_long_continuous_dialogue_chain_is_joined_with_evidence():
    from qiroocr.config import AppConfig
    from qiroocr.extraction.stable_dialogues import join_stable_dialogues
    rows=[sub(frame_start=a,frame_end=b,best_frame=a,start_time=a/25,end_time=(b+1)/25) for a,b in [(10,35),(39,60),(64,85),(90,110)]]
    count=join_stable_dialogues(rows,25,AppConfig(),lambda *a:{'confirmed':True,'frames':[{'frame':a[1].frame_start}]})
    assert count==3 and len([s for s in rows if not s.deleted])==1
    assert (rows[0].frame_start,rows[0].frame_end,rows[0].start_time,rows[0].end_time)==(10,110,.4,4.44)
    assert len(rows[0].validation['stable_join_members'])==3
    assert rows[0].validation_status=='pending' and rows[0].group_undo['frame_end']==35


def test_same_phrase_after_actual_gap_remains_separate():
    from qiroocr.config import AppConfig
    from qiroocr.extraction.stable_dialogues import join_stable_dialogues
    rows=[sub(),sub(frame_start=25,frame_end=40)]
    assert join_stable_dialogues(rows,25,AppConfig(),lambda *a:{'confirmed':False})==0
    assert not any(s.deleted for s in rows)


def test_artifact_between_fragments_requires_visual_confirmation():
    from qiroocr.config import AppConfig
    from qiroocr.extraction.stable_dialogues import join_stable_dialogues
    for matched in (False,True):
        rows=[sub(),sub(frame_start=21,frame_end=21,text='K'),sub(frame_start=24,frame_end=35)]
        count=join_stable_dialogues(rows,25,AppConfig(),lambda *a:{'confirmed':matched})
        assert count==(2 if matched else 0)
        assert rows[1].deleted==matched


@pytest.mark.parametrize('change',[{'edited':True},{'text':'另一句'},{'event_kind':'sign'},{'frame_start':200,'frame_end':210}])
def test_stable_join_preserves_manual_other_text_signs_and_large_gaps(change):
    from qiroocr.config import AppConfig
    from qiroocr.extraction.stable_dialogues import join_stable_dialogues
    rows=[sub(),sub(frame_start=25,frame_end=40,**{k:v for k,v in change.items() if k not in ('frame_start','frame_end')})]
    if 'frame_start' in change:rows[1].frame_start=change['frame_start'];rows[1].frame_end=change['frame_end']
    assert join_stable_dialogues(rows,25,AppConfig(),lambda *a:{'confirmed':True})==0


def test_low_presence_cannot_rewrite_candidate():
    s=sub(candidates=[{"text":"替代","frame":15,"confidence":.99}])
    answers=[decision("替代") for _ in range(3)]
    for answer in answers:answer["has_text"]=.6
    apply_decisions(s,answers,{"auto_correct":True})
    assert s.text=="中文" and s.validation_status=="review"


def test_decoder_failure_is_not_success():
    from qiroocr.extraction.prefetch import frames
    class Capture:
        def set(self,*args):pass
        def read(self):return False,None
    with pytest.raises(IOError,match="frame 0"):
        list(frames(Capture(),0,2))


def test_cancel_inflight_http(tmp_path):
    import threading,time,urllib.request
    from http.server import HTTPServer,BaseHTTPRequestHandler
    from qiroocr.extraction.pipeline import ExtractionCancelled
    entered=threading.Event();release=threading.Event();cancel=threading.Event()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            entered.set();release.wait(5)
            try:self.send_response(200);self.end_headers();self.wfile.write(b'{}')
            except (OSError,ValueError):pass
    server=HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.handle_request,daemon=True);thread.start()
    def trigger():
        entered.wait(3);cancel.set()
    interrupter=threading.Thread(target=trigger,daemon=True);interrupter.start()
    client=OneJevClient({'url':f'http://127.0.0.1:{server.server_port}','cache_dir':str(tmp_path)},is_cancelled=cancel.is_set)
    before=time.monotonic()
    try:
        with pytest.raises(ExtractionCancelled):client._fetch(urllib.request.Request(client.url),timeout=5)
        assert time.monotonic()-before<2
    finally:
        release.set();thread.join(2);interrupter.join(2);server.server_close()


def test_unknown_frame_count_mkv_uses_packet_timestamps(monkeypatch,tmp_path):
    import av
    from fractions import Fraction
    from qiroocr.extraction.timeline import load_timeline,AvCapture
    path=tmp_path/'packetized.mkv'
    with av.open(str(path),'w') as container:
        stream=container.add_stream('mpeg4',rate=25);stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
        for i in range(20):
            frame=av.VideoFrame.from_ndarray(np.full((48,64,3),i*10,np.uint8),format='rgb24')
            frame.pts=i;frame.time_base=Fraction(1,25)
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    original=av.open
    class PacketOnly:
        def __init__(self,*args,**kwargs):self.container=original(*args,**kwargs)
        def __getattr__(self,name):return getattr(self.container,name)
        def __enter__(self):return self
        def __exit__(self,*args):self.container.close()
        def decode(self,*args):pytest.fail('MKV with individual packet PTS must not decode all frames')
    with monkeypatch.context() as patch:
        patch.setattr(av,'open',PacketOnly)
        timeline=load_timeline(path)
    assert len(timeline.times)==20 and timeline.final==pytest.approx(.8)
    capture=AvCapture(path)
    try:
        for index in (0,7,19):
            capture.set(1,index);assert capture.read()[0]
    finally:capture.release()


def test_async_video_loading_is_responsive_and_cancellable(monkeypatch,tmp_path):
    import time,threading
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from qiroocr.main_window import MainWindow
    from qiroocr.extraction.pipeline import ExtractionCancelled
    app=QApplication.instance() or QApplication([])
    window=MainWindow(config_path=tmp_path/'cfg.json')
    entered=threading.Event();ticks=[]
    def slow_capture(path,is_cancelled=None,progress=None):
        entered.set()
        while not is_cancelled():time.sleep(.01)
        raise ExtractionCancelled()
    monkeypatch.setattr('qiroocr.extraction.timeline.AvCapture',slow_capture)
    timer=QTimer();timer.setInterval(5);timer.timeout.connect(lambda:ticks.append(1));timer.start()
    start=time.monotonic();window._load_video('slow.mkv',asynchronous=True)
    assert time.monotonic()-start<.1
    limit=time.monotonic()+2
    try:
        while (not entered.is_set() or len(ticks)<3) and time.monotonic()<limit:
            app.processEvents();time.sleep(.005)
        assert entered.is_set() and len(ticks)>=3 and window._busy()
        window._stop_extraction()
        while window._worker is not None and time.monotonic()<limit:
            app.processEvents();time.sleep(.005)
        assert window._worker is None and window._video_path is None
        assert 'canceled' in window._status.text().lower()
    finally:
        timer.stop()
        if window._worker is not None:window._worker.cancel();window._worker.wait(2000)
        app.processEvents();window.close()
