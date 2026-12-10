"""Presentation timestamps, cached independently of OCR and ground truth."""
from __future__ import annotations
import bisect
import hashlib
import json
import os
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

_TIMELINE_LOCK = threading.Lock()
_TIMELINE_MEM: dict[str, "Timeline"] = {}

_LIMITED_LUT = np.clip((np.arange(256, dtype=np.float32) - 16.0) * (255.0 / 219.0) + 0.5, 0, 255).astype(np.uint8)


class RoiCache:
    """Bounded in-memory BGR crop cache keyed by (zone_id, frame) shared across phases."""

    def __init__(self, max_bytes: int = 1024 * 1024 * 1024) -> None:
        self._max_bytes = max(16 * 1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._bytes = 0

    def get(self, zone_id: str, frame: int) -> np.ndarray | None:
        key = (zone_id, int(frame))
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, zone_id: str, frame: int, bgr: np.ndarray) -> None:
        if bgr is None or bgr.size == 0:
            return
        key = (zone_id, int(frame))
        sz = int(bgr.nbytes)
        if sz > self._max_bytes // 4:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= int(old.nbytes)
            while self._items and self._bytes + sz > self._max_bytes:
                _, evicted = self._items.popitem(last=False)
                self._bytes -= int(evicted.nbytes)
            self._items[key] = bgr
            self._bytes += sz

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0


def frame_luma(av_frame, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Extract the Y (grayscale) plane of [y0:y1, x0:x1] without converting the full frame."""
    name = getattr(getattr(av_frame, "format", None), "name", "")
    try:
        p = av_frame.planes[0]
        if name in ("yuv420p10le", "yuv422p10le", "yuv444p10le"):
            a = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[y0:y1, x0:x1]
            # Fused convertScaleAbs avoids uint16->uint8 shifts/copies and double rounding.
            return cv2.convertScaleAbs(a, alpha=(255.0 / 219.0) * 0.25, beta=-16.0 * (255.0 / 219.0))
        if name == "p010le":
            a = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[y0:y1, x0:x1]
            return cv2.convertScaleAbs(a, alpha=(255.0 / 219.0) / 256.0, beta=-16.0 * (255.0 / 219.0))
        if name in ("yuv420p", "yuv422p", "yuv444p", "nv12", "nv21"):
            a = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[y0:y1, x0:x1]
            return cv2.LUT(a, _LIMITED_LUT)
        if name in ("yuvj420p", "yuvj422p", "yuvj444p"):
            return np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[y0:y1, x0:x1].copy()
    except Exception:
        pass
    bgr = av_frame.to_ndarray(format="bgr24")[y0:y1, x0:x1]
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def frame_bgr(av_frame, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Convert only the zone rectangle [y0:y1, x0:x1] to BGR24 when the format is planar YUV."""
    name = getattr(getattr(av_frame, "format", None), "name", "")
    w = max(0, x1 - x0)
    h = max(0, y1 - y0)
    if w <= 0 or h <= 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    try:
        if name in ("nv12", "p010le"):
            # NVDEC/CUVID output: Y plane + interleaved UV plane; convert only the requested rectangle.
            ax0 = x0 & ~1
            ay0 = y0 & ~1
            ax1 = min(av_frame.width & ~1, (x1 + 1) & ~1)
            ay1 = min(av_frame.height & ~1, (y1 + 1) & ~1)
            if ax1 > ax0 and ay1 > ay0:
                py, puv = av_frame.planes[0], av_frame.planes[1]
                if name == "p010le":
                    yy = np.frombuffer(py, np.uint16).reshape(py.height, py.line_size // 2)[ay0:ay1, ax0:ax1]
                    uv = np.frombuffer(puv, np.uint16).reshape(puv.height, puv.line_size // 2)[ay0 // 2:ay1 // 2, ax0:ax1]
                    yy = (yy >> 8).astype(np.uint8)
                    uv = (uv >> 8).astype(np.uint8)
                else:
                    yy = np.frombuffer(py, np.uint8).reshape(py.height, py.line_size)[ay0:ay1, ax0:ax1]
                    uv = np.frombuffer(puv, np.uint8).reshape(puv.height, puv.line_size)[ay0 // 2:ay1 // 2, ax0:ax1]
                nv = np.concatenate([yy, uv])
                bgr = cv2.cvtColor(nv, cv2.COLOR_YUV2BGR_NV12)
                return bgr[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0].copy()
        if name in ("yuv420p", "yuv420p10le", "yuvj420p"):
            ax0 = x0 & ~1
            ay0 = y0 & ~3
            ax1 = min(av_frame.width & ~1, (x1 + 1) & ~1)
            ay1 = min(av_frame.height & ~3, (y1 + 3) & ~3)
            if ax1 > ax0 and ay1 > ay0:
                is_10 = name.endswith("10le")
                planes = []
                for i, (ra, rb, rc, rd) in enumerate((
                    (ay0, ay1, ax0, ax1),
                    (ay0 // 2, ay1 // 2, ax0 // 2, ax1 // 2),
                    (ay0 // 2, ay1 // 2, ax0 // 2, ax1 // 2),
                )):
                    p = av_frame.planes[i]
                    if is_10:
                        arr = np.frombuffer(p, np.uint16).reshape(p.height, p.line_size // 2)[ra:rb, rc:rd]
                        arr = (arr >> 2).astype(np.uint8)
                    else:
                        arr = np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[ra:rb, rc:rd]
                    planes.append(arr)
                W = ax1 - ax0
                yuv = np.concatenate([
                    planes[0],
                    np.ascontiguousarray(planes[1]).reshape(-1, W),
                    np.ascontiguousarray(planes[2]).reshape(-1, W),
                ])
                bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                return bgr[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0].copy()
    except Exception:
        pass
    return av_frame.to_ndarray(format="bgr24")[y0:y1, x0:x1].copy()


class FrameView:
    """Lazy view over an ``av.VideoFrame``: avoids converting the full frame to BGR24."""

    __slots__ = ("_frame", "_bgr_cache", "_luma_cache", "shape")

    def __init__(self, av_frame) -> None:
        self._frame = av_frame
        self._bgr_cache: np.ndarray | None = None
        self._luma_cache: dict[tuple[int, int, int, int], np.ndarray] | None = None
        self.shape = (int(av_frame.height), int(av_frame.width), 3)

    def luma(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        cache = self._luma_cache
        key = (x0, y0, x1, y1)
        if cache is not None:
            hit = cache.get(key)
            if hit is not None:
                return hit
        else:
            cache = self._luma_cache = {}
        arr = frame_luma(self._frame, x0, y0, x1, y1)
        cache[key] = arr
        return arr

    def crop_bgr(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        if self._bgr_cache is not None:
            return self._bgr_cache[y0:y1, x0:x1]
        return frame_bgr(self._frame, x0, y0, x1, y1)

    def full_bgr(self) -> np.ndarray:
        if self._bgr_cache is None:
            self._bgr_cache = self._frame.to_ndarray(format="bgr24")
        return self._bgr_cache

    def __getitem__(self, sl):
        if isinstance(sl, tuple) and len(sl) == 2 and isinstance(sl[0], slice) and isinstance(sl[1], slice):
            if sl[0].step is None and sl[1].step is None:
                h, w = self.shape[:2]
                y0 = 0 if sl[0].start is None else max(0, int(sl[0].start))
                y1 = h if sl[0].stop is None else min(h, int(sl[0].stop))
                x0 = 0 if sl[1].start is None else max(0, int(sl[1].start))
                x1 = w if sl[1].stop is None else min(w, int(sl[1].stop))
                return self.crop_bgr(x0, y0, x1, y1)
        return self.full_bgr()[sl]


@dataclass
class Timeline:
    times: list[float]
    final: float
    fps_num: int
    fps_den: int
    variable: bool = False
    origin_pts: int = 0

    def seconds(self, frame):
        return self.times[max(0, frame)] if frame < len(self.times) else self.final

    def index(self, seconds):
        return max(0, min(len(self.times), bisect.bisect_left(self.times, seconds - 1e-7)))

    def apply(self, sub):
        sub.start_time = self.seconds(sub.frame_start)
        sub.end_time = self.seconds(sub.frame_end + 1)
        for point in sub.track:
            point["time"] = self.seconds(point["frame"])


def _iter_bmff_boxes(buf: bytes | memoryview, start: int = 0, end: int | None = None):
    """Iterate ISO BMFF (MP4/MOV) atoms inside an in-memory buffer."""
    limit = len(buf) if end is None else end
    pos = start
    while pos + 8 <= limit:
        size = int.from_bytes(buf[pos:pos + 4], "big")
        btype = bytes(buf[pos + 4:pos + 8])
        hdr = 8
        if size == 1:
            if pos + 16 > limit:
                break
            size = int.from_bytes(buf[pos + 8:pos + 16], "big")
            hdr = 16
        elif size == 0:
            size = limit - pos
        if size < hdr or pos + size > limit:
            break
        yield btype, pos + hdr, pos + size
        pos += size


def _find_child_box(buf: bytes | memoryview, start: int, end: int, target: bytes) -> tuple[int, int] | None:
    for btype, cstart, cend in _iter_bmff_boxes(buf, start, end):
        if btype == target:
            return cstart, cend
    return None


def _read_mp4_moov(video: Path) -> bytes | None:
    """Read only the 'moov' atom of an MP4/MOV file, skipping 'mdat' in O(1)."""
    try:
        file_size = video.stat().st_size
        with video.open("rb") as fh:
            pos = 0
            while pos + 8 <= file_size:
                fh.seek(pos)
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                size = struct.unpack(">I", hdr[:4])[0]
                btype = hdr[4:8]
                hlen = 8
                if size == 1:
                    ext = fh.read(8)
                    if len(ext) < 8:
                        break
                    size = struct.unpack(">Q", ext)[0]
                    hlen = 16
                elif size == 0:
                    size = file_size - pos
                if size < hlen or pos + size > file_size:
                    break
                if btype == b"moov":
                    payload_len = size - hlen
                    if payload_len > 64 * 1024 * 1024:
                        return None
                    return fh.read(payload_len)
                pos += size
    except OSError:
        return None
    return None


def _parse_moov_video_pts(moov: bytes, expected_frames: int, expected_timescale: int) -> tuple[list[int], int] | None:
    """Extract (sorted_pts, last_duration) directly from mdhd/stts/ctts in 'moov'."""
    mv = memoryview(moov)
    for btype, t_start, t_end in _iter_bmff_boxes(mv, 0, len(mv)):
        if btype != b"trak":
            continue
        mdia = _find_child_box(mv, t_start, t_end, b"mdia")
        if not mdia:
            continue
        hdlr = _find_child_box(mv, mdia[0], mdia[1], b"hdlr")
        if not hdlr or hdlr[1] - hdlr[0] < 12 or bytes(mv[hdlr[0] + 8:hdlr[0] + 12]) != b"vide":
            continue
        mdhd = _find_child_box(mv, mdia[0], mdia[1], b"mdhd")
        if not mdhd or mdhd[1] - mdhd[0] < 20:
            continue
        ver = mv[mdhd[0]]
        ts_off = mdhd[0] + (20 if ver == 1 else 12)
        if ts_off + 4 > mdhd[1]:
            continue
        timescale = struct.unpack_from(">I", mv, ts_off)[0]
        if timescale != expected_timescale or timescale <= 0:
            return None
        minf = _find_child_box(mv, mdia[0], mdia[1], b"minf")
        stbl = _find_child_box(mv, minf[0], minf[1], b"stbl") if minf else None
        stts = _find_child_box(mv, stbl[0], stbl[1], b"stts") if stbl else None
        if not stts or stts[1] - stts[0] < 8:
            continue
        stts_count = struct.unpack_from(">I", mv, stts[0] + 4)[0]
        if stts[0] + 8 + stts_count * 8 > stts[1]:
            return None
        dts_list: list[int] = []
        dts = 0
        last_dur = 0
        for i in range(stts_count):
            cnt, delta = struct.unpack_from(">II", mv, stts[0] + 8 + i * 8)
            last_dur = delta
            for _ in range(cnt):
                dts_list.append(dts)
                dts += delta
        if expected_frames and len(dts_list) != expected_frames:
            return None
        ctts = _find_child_box(mv, stbl[0], stbl[1], b"ctts")
        if ctts and ctts[1] - ctts[0] >= 8:
            cver = mv[ctts[0]]
            ccount = struct.unpack_from(">I", mv, ctts[0] + 4)[0]
            if ctts[0] + 8 + ccount * 8 > ctts[1]:
                return None
            fmt = ">Ii" if cver == 1 else ">II"
            offsets: list[int] = []
            for i in range(ccount):
                cnt, off = struct.unpack_from(fmt, mv, ctts[0] + 8 + i * 8)
                offsets.extend([off] * cnt)
            if len(offsets) != len(dts_list):
                return None
            pts_list = [d + o for d, o in zip(dts_list, offsets)]
        else:
            pts_list = dts_list
        pts_list.sort()
        if not pts_list or len(set(pts_list)) != len(pts_list):
            return None
        return pts_list, last_dur
    return None


def _try_fast_mp4_timeline(video: Path, container, stream, rate: Fraction) -> Timeline | None:
    """Build Timeline from the MP4 'moov' header without reading every video packet."""
    if not any(tag in (container.format.name or "") for tag in ("mp4", "mov", "m4a", "3gp")):
        return None
    tb = Fraction(stream.time_base)
    if tb.numerator != 1 or not stream.frames:
        return None
    moov = _read_mp4_moov(video)
    if not moov:
        return None
    parsed = _parse_moov_video_pts(moov, int(stream.frames), int(tb.denominator))
    if not parsed:
        return None
    raw_pts, last_dur = parsed
    # First packets reveal the actual origin PTS (adjusted for 'elst' atoms in PyAV).
    head_pts: list[int] = []
    for i, pkt in enumerate(container.demux(stream)):
        if pkt.pts is not None and pkt.size:
            head_pts.append(int(pkt.pts))
        if i >= 24:
            break
    if not head_pts:
        return None
    origin = min(head_pts)
    base = raw_pts[0]
    times = [float((p - base) * tb) for p in raw_pts]
    last_duration = float(last_dur * tb) or float(1 / rate)
    variable = any(abs((b - a) - float(1 / rate)) > max(1e-6, float(tb))
                   for a, b in zip(times, times[1:]))
    return Timeline(times, times[-1] + last_duration, rate.numerator, rate.denominator, variable, origin)


def _write_timeline_cache(target: Path, timeline: Timeline) -> None:
    """Write cached timestamps JSON safely under concurrent thread or process access."""
    temp = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    payload = json.dumps(timeline.__dict__)
    try:
        temp.write_text(payload, encoding="utf-8")
        for attempt in range(3):
            try:
                temp.replace(target)
                return
            except PermissionError:
                if attempt == 2:
                    return
                time.sleep(0.02)
    except OSError:
        return
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def load_timeline(video_path, is_cancelled=None, progress=None):
    def check():
        if is_cancelled and is_cancelled():
            from qiroocr.extraction.pipeline import ExtractionCancelled
            raise ExtractionCancelled()
    check()
    import av
    video = Path(video_path)
    stat = video.stat()
    identity = f"pts-v3:{video.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    with _TIMELINE_LOCK:
        mem = _TIMELINE_MEM.get(identity)
    if mem is not None:
        return mem
    root = Path(__file__).resolve().parents[3] / ".cache" / "timestamps"
    root.mkdir(parents=True, exist_ok=True)
    target = root / (hashlib.sha256(identity.encode()).hexdigest() + ".json")
    if target.exists():
        try:
            tl = Timeline(**json.loads(target.read_text(encoding="utf-8")))
            with _TIMELINE_LOCK:
                _TIMELINE_MEM[identity] = tl
            return tl
        except (OSError, ValueError, TypeError):
            pass
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if not rate:
            raise ValueError("Could not determine the video time base")
        rate = Fraction(rate)
        fast = _try_fast_mp4_timeline(video, container, stream, rate)
        if fast is not None:
            _write_timeline_cache(target, fast)
            with _TIMELINE_LOCK:
                _TIMELINE_MEM[identity] = fast
            return fast
        rows=[]
        last_update=0.0
        missing_pts=False
        packetized_mkv='matroska' in container.format.name and stream.codec_context.name in ('h264','hevc','mpeg4','mpeg2video','vp8')
        duration=float(container.duration or 0)/av.time_base
        for packet in container.demux(stream):
            check()
            if packet.pts is not None and packet.size: rows.append((int(packet.pts),int(packet.duration or 0)))
            elif packet.size: missing_pts=True
            now=time.monotonic()
            if progress and now-last_update>=.25:
                last_update=now
                progress('Indexing timestamps',min(duration,float(packet.pts or 0)*float(stream.time_base)),duration)
        rows.sort()
        tb = Fraction(stream.time_base)
        expected = stream.frames
    if not rows:
        raise ValueError("The video contains no usable PTS")
    # Containers that pack multiple frames per packet require the decoded index.
    # Matroska demuxing yields its individual video frames (including unlaced frames).
    # stream.frames==0 is normal for MKV, not evidence of multi-frame packets.
    # Other unknown containers/codecs, missing/duplicate timestamps or a known count
    # mismatch retain the decoded-index fallback.
    if missing_pts or len({r[0] for r in rows}) != len(rows) or (expected and expected != len(rows)) or (not expected and not packetized_mkv):
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            rows=[]
            for frame in container.decode(stream):
                check()
                if frame.pts is not None: rows.append((int(frame.pts),int(frame.duration or 0)))
                now=time.monotonic()
                if progress and now-last_update>=.25:
                    last_update=now
                    progress('Indexing frames',float(frame.pts or 0)*float(stream.time_base),duration)
        rows.sort()
    check()
    if not rows: raise ValueError('The video contains no frames with usable PTS')
    origin = rows[0][0]
    times = [float((pts - origin) * tb) for pts, duration in rows]
    last_duration = float(rows[-1][1] * tb) or float(1 / rate)
    variable = any(abs((b - a) - float(1 / rate)) > max(1e-6, float(tb))
                   for a, b in zip(times, times[1:]))
    timeline = Timeline(times, times[-1] + last_duration, rate.numerator, rate.denominator, variable, origin)
    _write_timeline_cache(target, timeline)
    with _TIMELINE_LOCK:
        _TIMELINE_MEM[identity] = timeline
    return timeline


class AvCapture:
    """OpenCV-compatible access using PTS seeks and sequential PyAV decoding."""
    def __init__(self, path, is_cancelled=None, progress=None):
        import av
        self.timeline = load_timeline(path,is_cancelled,progress)
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self._hw_ctx = open_hw_decoder(self.stream)
        self.hw_decoder = self._hw_ctx.name if self._hw_ctx is not None else None
        self.iterator = self._frames()
        self.origin = self.timeline.origin_pts
        self.target, self.current, self.pending = 0, 0, None
        self.closed = False
        self.exhausted = False
        # Decode short forward jumps instead of seeking: validation and boundary review
        # request frames in chronological order.
        self.forward_window = 250

    def _frames(self):
        """Frame iterator: NVDEC/CUVID when active, falling back silently to software."""
        ctx = self._hw_ctx
        if ctx is None:
            yield from self.container.decode(self.stream)
            return
        try:
            for pkt in self.container.demux(self.stream):
                for frame in ctx.decode(pkt):
                    yield frame
        except Exception as exc:  # pragma: no cover - driver-dependent
            print(f"{ctx.name} decoding failed ({type(exc).__name__}: {exc}); using CPU",
                  file=sys.stderr, flush=True)
            self._hw_ctx = None
            self.hw_decoder = None
            seconds = self.timeline.seconds(self.target)
            offset = self.origin + int(seconds / float(self.stream.time_base))
            self.container.seek(offset, stream=self.stream, backward=True)
            yield from self.container.decode(self.stream)

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FPS: self.timeline.fps_num / self.timeline.fps_den,
                cv2.CAP_PROP_FRAME_COUNT: len(self.timeline.times),
                cv2.CAP_PROP_FRAME_WIDTH: self.stream.codec_context.width,
                cv2.CAP_PROP_FRAME_HEIGHT: self.stream.codec_context.height,
                cv2.CAP_PROP_POS_FRAMES: self.current}.get(prop, 0)

    def set(self, prop, value):
        import cv2
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        target = max(0, int(value))
        if target == self.current and not self.exhausted:
            self.target = target
            return True
        forward = target - self.current
        self.target = target
        if self.target >= len(self.timeline.times):
            self.exhausted = False
            self.iterator = iter(())
            return True
        if 0 < forward <= self.forward_window and not self.exhausted:
            # For a short forward jump, decoding from here is cheaper than seeking back
            # to the previous keyframe. grab() advances to the requested frame;
            # the PTS identifies the same frame either way.
            return True
        self.exhausted = False
        seconds = self.timeline.seconds(self.target)
        offset = self.origin + int(seconds / float(self.stream.time_base))
        self.container.seek(offset, stream=self.stream, backward=True)
        if self._hw_ctx is not None:
            try:
                self._hw_ctx.flush_buffers()
            except Exception:
                self._hw_ctx = None
                self.hw_decoder = None
        self.iterator = self._frames()
        self.pending = None
        self.current = self.target
        return True

    def grab(self):
        for frame in self.iterator:
            if frame.pts is None:
                raise ValueError("Frame without PTS: timing cannot be guaranteed")
            seconds = float((frame.pts - self.origin) * self.stream.time_base)
            if seconds + 1e-6 < self.timeline.seconds(self.target):
                continue
            if abs(seconds-self.timeline.seconds(self.target))>max(1e-6,float(self.stream.time_base)):
                raise ValueError("The decoded frame does not match the PTS index")
            self.pending = frame
            self.current = self.target + 1
            self.target += 1
            return True
        self.exhausted = True
        return False

    def retrieve(self):
        return (True, self.pending.to_ndarray(format="bgr24")) if self.pending is not None else (False, None)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def read_view(self):
        if not self.grab():
            return False, None
        return True, FrameView(self.pending)

    def read_crop(self, x: int, y: int, w: int, h: int):
        if not self.grab():
            return False, None
        return True, frame_bgr(self.pending, x, y, x + w, y + h)

    def release(self):
        if not self.closed:
            self.closed = True
            self._hw_ctx = None
            self.container.close()


_HW_DECODERS = {"h264": "h264_cuvid", "hevc": "hevc_cuvid"}
_HW_MIN_SIDE = 2560


def open_hw_decoder(stream, min_side: int | None = None):
    """Open an NVDEC/CUVID decoder for ``stream``, or return ``None`` (CPU decode).

    Only enabled where measured faster with identical PTS (H.264/HEVC with side >= 2560 px;
    at FHD software already runs at ~1700 fps). ``QIRO_HW_DECODE=0`` disables it and ``=1``
    forces it at any resolution. Returns ``None`` quietly on hosts without NVIDIA or CUVID.
    """
    mode = os.environ.get("QIRO_HW_DECODE", "auto").strip().lower()
    if mode in ("0", "off", "false", "no", "cpu"):
        return None
    try:
        import av
        cc = stream.codec_context
        dec = _HW_DECODERS.get(cc.name)
        if not dec or dec not in av.codecs_available:
            return None
        side = max(int(cc.width or 0), int(cc.height or 0))
        need = _HW_MIN_SIDE if min_side is None else int(min_side)
        if mode not in ("1", "on", "true", "yes", "force") and side < need:
            return None
        ctx = av.Codec(dec, "r").create()
        ctx.extradata = cc.extradata
        ctx.width = cc.width
        ctx.height = cc.height
        ctx.open()
        return ctx
    except Exception:
        return None
