import threading

from qiroocr.config import AppConfig
from qiroocr.models import Preset
from qiroocr import session


def test_async_checkpoint_is_opt_in_and_flushes_latest(tmp_path, monkeypatch):
    cfg = AppConfig()
    saver = session.SessionSaver("video.mp4", Preset(name="x"), cfg)
    saver.session.path = tmp_path / "sync.json"
    saver.on_ocr({}, 1, 0, 100)
    assert session.load(saver.session.path).last_frame == 1
    assert saver._thread is None

    cfg.output["speed_async_session"] = True
    saver = session.SessionSaver("video.mp4", Preset(name="x"), cfg)
    saver.session.path = tmp_path / "async.json"
    started, release = threading.Event(), threading.Event()
    original = session._commit
    def blocked(path, ticket, payload):
        started.set()
        assert release.wait(5)
        return original(path, ticket, payload)
    monkeypatch.setattr(session, "_commit", blocked)
    try:
        saver.on_ocr({}, 2, 0, 100)
        assert started.wait(5)
        saver.on_ocr({}, 3, 0, 100)
    finally:
        release.set()
        saver.flush()
    assert session.load(saver.session.path).last_frame == 3
