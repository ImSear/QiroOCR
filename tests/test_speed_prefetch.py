from qiroocr.extraction.prefetch import frames


class Capture:
    def set(self, prop, value):
        self.index = value

    def read(self):
        index = self.index
        self.index += 1
        return True, index


def test_prefetch_capacity_preserves_order_and_default():
    expected = [(i, i) for i in range(3, 24)]
    assert list(frames(Capture(), 3, 23)) == expected
    assert list(frames(Capture(), 3, 23, capacity=8)) == expected
