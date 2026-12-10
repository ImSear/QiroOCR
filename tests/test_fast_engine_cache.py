"""Complete must free the GPU sessions a previous Fast run left cached."""

import qiroocr_fast.local_ocr as local_ocr
from qiroocr.extraction import runner


def test_release_engine_cache_empties_cache(monkeypatch):
    monkeypatch.setattr(local_ocr, "_ENGINE_CACHE", {("CUDAExecutionProvider", 960): ("prov", [])})
    assert local_ocr.release_engine_cache() == 1
    assert local_ocr._ENGINE_CACHE == {}
    assert local_ocr.release_engine_cache() == 0


def test_complete_path_releases_fast_cache(monkeypatch):
    monkeypatch.setattr(local_ocr, "_ENGINE_CACHE", {("CUDAExecutionProvider", 960): ("prov", [])})
    runner._release_fast_engine_cache()
    assert local_ocr._ENGINE_CACHE == {}
