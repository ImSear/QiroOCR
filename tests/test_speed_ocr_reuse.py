import numpy as np

from qiroocr.extraction.paddle_runner import OcrPool


def test_ocr_reuse_is_opt_in_and_requires_identical_input():
    pool = OcrPool()
    calls = []
    pool._batch_uncached = lambda lang, images: calls.append((lang, len(images))) or [[int(im.sum())] for im in images]
    image = np.zeros((2, 2), dtype=np.uint8)
    assert pool.batch("ch", [image]) == [[0]]
    assert pool.batch("ch", [image]) == [[0]]
    assert calls == [("ch", 1), ("ch", 1)]
    pool.reuse_cache = {}
    assert pool.batch("ch", [image]) == [[0]]
    assert pool.batch("ch", [image.copy()]) == [[0]]
    assert pool.batch("en", [image]) == [[0]]
    image[0, 0] = 1
    assert pool.batch("ch", [image]) == [[1]]
    assert calls == [("ch", 1), ("ch", 1), ("ch", 1), ("en", 1), ("ch", 1)]
