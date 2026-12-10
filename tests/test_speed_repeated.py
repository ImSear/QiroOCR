from types import SimpleNamespace

from qiroocr.validation.runner import _skip_repeated


def test_skip_repeated_is_opt_in_and_requires_confirmed_matching_reading():
    previous = SimpleNamespace(text="你好", zone_id="z", validation_status="confirmed", deleted=False)
    sub = SimpleNamespace(text="你好", zone_id="z", event_kind="dialogue", confidence=.99)
    assert not _skip_repeated(sub, previous, True, False)
    assert _skip_repeated(sub, previous, True, True)
    assert not _skip_repeated(sub, previous, False, True)
    previous.validation_status = "review"
    assert not _skip_repeated(sub, previous, True, True)
    previous.validation_status = "confirmed"
    sub.text = "再见"
    assert not _skip_repeated(sub, previous, True, True)
