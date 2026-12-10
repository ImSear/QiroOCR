import numpy as np

from qiroocr.extraction.pipeline import _text_mask
from qiroocr.extraction.paddle_runner import FastCpuOcr


def test_reused_kernels_preserve_masks_and_signatures(monkeypatch):
    rng = np.random.default_rng(123)
    image = rng.integers(0, 256, (24, 80, 3), dtype=np.uint8)
    gray = image[:, :, 0].copy()
    assert np.array_equal(_text_mask(gray), _text_mask(gray, True))
    monkeypatch.delenv("QIRO_SPEED_KERNELS", raising=False)
    baseline = FastCpuOcr._signature(image)
    monkeypatch.setenv("QIRO_SPEED_KERNELS", "1")
    assert np.array_equal(baseline, FastCpuOcr._signature(image))
