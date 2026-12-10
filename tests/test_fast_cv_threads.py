"""The Fast engine must not leave OpenCV pinned to one thread after it returns."""

import cv2
import pytest

import qiroocr_fast.pipeline as fast_pipeline


def _pin_one_thread(*_args, **_kwargs):
    cv2.setNumThreads(1)
    return {"lines": []}


def _pin_and_fail(*_args, **_kwargs):
    cv2.setNumThreads(1)
    raise RuntimeError("boom")


@pytest.mark.parametrize("body", [_pin_one_thread, _pin_and_fail])
def test_run_restores_cv_threads(monkeypatch, body):
    prev = cv2.getNumThreads()
    target = 3 if prev != 3 else 4
    cv2.setNumThreads(target)
    try:
        monkeypatch.setattr(fast_pipeline, "_run_body", body)
        if body is _pin_and_fail:
            with pytest.raises(RuntimeError):
                fast_pipeline.run(None)
        else:
            fast_pipeline.run(None)
        assert cv2.getNumThreads() == target
    finally:
        cv2.setNumThreads(prev)
