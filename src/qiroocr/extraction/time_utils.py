"""Frame/time compatibility without importing Paddle or videocr in the GUI."""
from fractions import Fraction


def get_frame_index(text, fps):
    parts = [Fraction(p) for p in text.split(":")]
    seconds = sum(value * 60 ** i for i, value in enumerate(reversed(parts)))
    return int(seconds * Fraction(str(fps)))


def get_srt_timestamp(frame_index, fps):
    return srt_time(frame_index / fps)


def srt_time(seconds):
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
