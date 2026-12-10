"""Asynchronous hardware-accelerated video preview with SnapCue-style exact seeks.

One Playback instance must only be touched by its owning worker thread.
"""
from __future__ import annotations

import bisect
from collections import OrderedDict, deque
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

_DEFAULT_DRAFT_SIZE = (960, 540)
_HISTORY = 8              # Trailing GOP frames decoded/cached so backward steps hit memory.
_STEP_PREFETCH = 2        # Sequential forward frames prefetched after an exact seek.
_FORWARD_WINDOW = 60      # Short forward jump decoded sequentially without a keyframe seek.


def _hw_order(hwaccel: str) -> list[str]:
    mode = str(hwaccel or "auto").strip().lower()
    if mode in ("0", "off", "false", "no", "cpu", "sw", "software"):
        return []
    if mode in ("d3d11va", "cuda", "nvdec", "dxva2"):
        return [mode]
    return ["d3d11va", "cuda"]


def _resize_fit(bgr: np.ndarray, max_size: tuple[int, int] | None) -> np.ndarray:
    if max_size is None or bgr is None or bgr.size == 0:
        return bgr
    mw, mh = int(max_size[0]), int(max_size[1])
    if mw <= 0 or mh <= 0:
        return bgr
    h, w = bgr.shape[:2]
    if w <= mw and h <= mh:
        return bgr
    import cv2

    scale = min(mw / w, mh / h)
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


class Playback:
    """Single-thread PyAV video reader with exact PTS matching and trailing GOP cache."""

    def __init__(
        self,
        hwaccel: str = "auto",
        max_size: tuple[int, int] | None = None,
        draft_max_size: tuple[int, int] | None = _DEFAULT_DRAFT_SIZE,
    ) -> None:
        self.hwaccel = str(hwaccel or "auto")
        self.max_size = max_size
        self.draft_max_size = draft_max_size
        self.container = None
        self.stream = None
        self.timeline = None
        self.backend = "cpu"
        self.source_width = 0
        self.source_height = 0
        self.total_frames = 0
        self.fps = 0.0
        self._hw_ctx = None
        self._next: int | None = None
        self._draft: tuple[int, np.ndarray] | None = None
        self._iter = None
        self._closed = False
        self.recent_frames: list[tuple[int, np.ndarray]] = []

    def open(self, path: str | Path) -> "Playback":
        import av
        from qiroocr.extraction.timeline import load_timeline, open_hw_decoder

        video_path = str(path)
        self.timeline = load_timeline(video_path)
        self.total_frames = len(self.timeline.times)
        self.fps = (
            float(self.timeline.fps_num) / float(self.timeline.fps_den or 1)
            if self.timeline.fps_den
            else 25.0
        )
        self.container = av.open(video_path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        cc = self.stream.codec_context
        self.source_width = int(cc.width or 0)
        self.source_height = int(cc.height or 0)
        self.backend = "cpu"
        for candidate in _hw_order(self.hwaccel):
            if candidate == "cuda":
                ctx = open_hw_decoder(self.stream)
                if ctx is not None:
                    self._hw_ctx = ctx
                    self.backend = ctx.name
                    break
        self._reset_iterator()
        self._next = 0
        self._closed = False
        return self

    def close(self) -> None:
        self._closed = True
        self._iter = None
        self._hw_ctx = None
        self.recent_frames.clear()
        self._draft = None
        container = self.container
        self.container = None
        self.stream = None
        if container is not None:
            try:
                container.close()
            except Exception:
                pass

    def _ensure_open(self) -> None:
        if self._closed or self.container is None or self.stream is None:
            raise RuntimeError("Playback is closed")

    def _reset_iterator(self) -> None:
        self._iter = self._frames_generator()

    def _frames_generator(self):
        container = self.container
        stream = self.stream
        if container is None or stream is None:
            return
        ctx = self._hw_ctx
        if ctx is None:
            yield from container.decode(stream)
            return
        try:
            for pkt in container.demux(stream):
                for frame in ctx.decode(pkt):
                    yield frame
        except Exception:
            self._hw_ctx = None
            self.backend = "cpu"
            yield from container.decode(stream)

    def frames(self) -> int:
        return self.total_frames

    def _pts_seconds(self, frame) -> float | None:
        pts = getattr(frame, "pts", None)
        if pts is None or self.timeline is None or self.stream is None:
            return None
        origin = getattr(self.timeline, "origin_pts", 0)
        return float((pts - origin) * self.stream.time_base)

    def _frame_index(self, frame, fallback: int) -> int:
        sec = self._pts_seconds(frame)
        if sec is None or self.timeline is None or not self.timeline.times:
            if self.total_frames <= 0:
                return max(0, fallback)
            return max(0, min(fallback, self.total_frames - 1))
        times = self.timeline.times
        pos = bisect.bisect_left(times, sec)
        if pos <= 0:
            return 0
        if pos >= len(times):
            return len(times) - 1
        return pos - 1 if abs(sec - times[pos - 1]) <= abs(times[pos] - sec) else pos

    def _to_bgr(self, frame, max_size: tuple[int, int] | None) -> np.ndarray:
        arr = frame.to_ndarray(format="bgr24")
        return _resize_fit(arr, max_size)

    def _seek_container(self, target_seconds: float) -> None:
        origin = getattr(self.timeline, "origin_pts", 0) if self.timeline is not None else 0
        tb = float(self.stream.time_base) or 1e-6
        offset = origin + int(round(max(0.0, target_seconds) / tb))
        self.container.seek(offset, stream=self.stream, backward=True)
        if self._hw_ctx is not None:
            try:
                self._hw_ctx.flush_buffers()
            except Exception:
                self._hw_ctx = None
                self.backend = "cpu"
        self._reset_iterator()
        self._next = None

    def read_next_fast(
        self,
        should_abort: Callable[[], bool] | None = None,
        size: tuple[int, int] | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """Decode the next frame sequentially without seeking."""
        self._ensure_open()
        if self._iter is None:
            self._reset_iterator()
        out_size = self.max_size if size is None else size
        fallback = 0 if self._next is None else self._next
        try:
            for frame in self._iter:
                if should_abort is not None and should_abort():
                    return None
                idx = self._frame_index(frame, fallback)
                bgr = self._to_bgr(frame, out_size)
                self._next = idx + 1
                return idx, bgr
        except Exception:
            self._iter = None
            return None
        return None

    def seek(
        self,
        frame_idx: int,
        draft: bool = False,
        should_abort: Callable[[], bool] | None = None,
    ) -> tuple[int, np.ndarray, bool] | None:
        """Seek to ``frame_idx`` using exact PTS landing and a trailing HISTORY ring buffer.

        Returns ``(decoded_idx, bgr, is_exact)`` or ``None`` if aborted/EOF.
        When ``draft=True`` (active drag scrub), returns the first decoded keyframe (or the
        exact frame if within 4 frames of the keyframe) without converting skipped frames.
        """
        self._ensure_open()
        last_valid = max(0, self.total_frames - 1) if self.total_frames > 0 else 0
        target = max(0, min(int(frame_idx), last_valid)) if self.total_frames > 0 else max(0, int(frame_idx))
        target_sec = (
            self.timeline.seconds(target) if self.timeline is not None else 0.0
        )
        self.recent_frames = []

        # Fast forward step from current decoder position (avoid expensive keyframe seek).
        seq_from_here = (
            self._next is not None and 0 <= target - self._next <= _FORWARD_WINDOW
        )
        attempts: list[float | None] = ([None] if seq_from_here else []) + [
            0.0,
            2.0,
            6.0,
            float("inf"),
        ]
        # Note: attempt values represent extra rewind (s) if a muxer lands past target.
        for attempt_idx, rewind_s in enumerate(attempts):
            if should_abort is not None and should_abort():
                return None
            is_seq_attempt = rewind_s is None
            if not is_seq_attempt:
                seek_sec = 0.0 if rewind_s == float("inf") else max(0.0, target_sec - rewind_s)
                self._seek_container(seek_sec)
            elif self._iter is None:
                self._reset_iterator()

            trail: deque[tuple[int, np.ndarray]] = deque(maxlen=_HISTORY)
            trail_start = max(0, target - _HISTORY + 1)
            fallback = target if (is_seq_attempt and self._next is None) else (self._next or 0)
            half_frame = 0.5 / max(1.0, self.fps)
            tol = max(1e-4, float(self.stream.time_base) * 0.5, half_frame * 0.25)
            first_frame = True

            for frame in self._iter:
                if should_abort is not None and should_abort():
                    return None
                sec = self._pts_seconds(frame)
                idx = self._frame_index(frame, fallback)
                fallback = idx + 1

                if first_frame:
                    first_frame = False
                    # If seek landed past target (or seq cursor drifted), rewind farther.
                    if (
                        not draft
                        and idx > target
                        and (sec is None or sec - target_sec > tol)
                        and attempt_idx < len(attempts) - 1
                    ):
                        break

                if draft:
                    # Near enough to reach exact frame in microseconds without stalling.
                    if 0 <= target - idx <= 4:
                        pass
                    elif idx == target or (sec is not None and abs(sec - target_sec) <= tol):
                        bgr = self._to_bgr(frame, self.max_size)
                        self._next = idx + 1
                        self.recent_frames = [(idx, bgr)]
                        self._draft = (idx, bgr)
                        return idx, bgr, True
                    else:
                        draft_bgr = self._to_bgr(frame, self.draft_max_size or self.max_size)
                        self._next = idx + 1
                        self._draft = (idx, draft_bgr)
                        return idx, draft_bgr, False

                if idx < target and (sec is None or sec + tol < target_sec):
                    # SnapCue optimization: zero BGR conversion outside trailing HISTORY frames.
                    if idx >= trail_start:
                        trail.append((idx, self._to_bgr(frame, self.max_size)))
                    continue

                bgr = self._to_bgr(frame, self.max_size)
                trail.append((idx, bgr))
                self.recent_frames = list(trail)
                self._next = idx + 1
                self._draft = None
                return idx, bgr, True
            else:
                # Reached EOF cleanly: if container ended slightly before target, keep last trail frame.
                if trail:
                    idx, bgr = trail[-1]
                    self.recent_frames = list(trail)
                    self._next = idx + 1
                    return idx, bgr, idx == target
                return None

            # Sequential retry failed (overshot); fall back to keyframe seek.
            seq_from_here = False
        return None


def open_playback(
    path: str | Path,
    hwaccel: str = "auto",
    max_size: tuple[int, int] | None = None,
) -> Playback:
    return Playback(hwaccel, max_size).open(path)


class AsyncPreviewReader:
    """Asynchronous preview reader with exact-only LRU cache, trailing GOP history, and prefetch."""

    def __init__(
        self,
        path: str | Path,
        on_frame: Callable[[int, Any, int, int, bool], None] | None,
        max_size: tuple[int, int] | None = (1920, 1080),
        hwaccel: str = "auto",
        cache_frames: int = 96,
        prefetch_frames: int = 24,
        draft_max_size: tuple[int, int] | None = _DEFAULT_DRAFT_SIZE,
    ) -> None:
        self._path = Path(path)
        self._on_frame = on_frame
        self._max_size = max_size
        self._hwaccel = str(hwaccel or "auto")
        self._cache_limit = max(8, int(cache_frames))
        self._prefetch_limit = max(2, int(prefetch_frames))
        self._draft_max_size = draft_max_size

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        # Exact frames only: never store keyframe drafts under a different target index.
        self._cache: OrderedDict[int, tuple[Any, int, int]] = OrderedDict()
        # Transient draft preview for the currently dragged frame index (never returned by exact lookup).
        self._draft_preview: tuple[int, Any, int, int] | None = None

        self._req_idx: int | None = None
        self._last_req_idx: int = 0
        self._req_exact: bool = True
        self._req_gen: int = 0
        self._pending_seek: int | None = None
        self._playing: bool = False
        self._play_cursor: int = 0
        self._idle_step_origin: int | None = None

        self._closed: bool = False
        self._opened: bool = False
        self._open_error: BaseException | None = None
        self._width = 0
        self._height = 0
        self._total_frames = 0
        self._fps = 0.0
        self._backend = "cpu"

        self._thread = threading.Thread(
            target=self._worker,
            name="QiroOCR-Preview",
            daemon=True,
        )
        self._thread.start()

    def info(self) -> tuple[int, int, int, float, str]:
        with self._lock:
            return (
                self._width,
                self._height,
                self._total_frames,
                self._fps,
                self._backend,
            )

    def _put_exact(self, frame_idx: int, bgr: Any, vw: int, vh: int) -> None:
        key = int(frame_idx)
        with self._lock:
            self._cache[key] = (bgr, vw, vh)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            if self._draft_preview is not None and self._draft_preview[0] == key:
                self._draft_preview = None

    def get_cached(
        self, frame_idx: int, allow_draft: bool = True
    ) -> tuple[Any, int, int] | None:
        key = int(frame_idx)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            if (
                allow_draft
                and self._draft_preview is not None
                and self._draft_preview[0] == key
            ):
                _, bgr, vw, vh = self._draft_preview
                return (bgr, vw, vh)
            return None

    def get_scrub_cached(
        self, frame_idx: int
    ) -> tuple[Any, int, int, bool] | None:
        key = int(frame_idx)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                bgr, vw, vh = hit
                return (bgr, vw, vh, True)
            if self._draft_preview is not None and self._draft_preview[0] == key:
                _, bgr, vw, vh = self._draft_preview
                return (bgr, vw, vh, False)
            return None

    def latest_request(self) -> tuple[int, int]:
        with self._lock:
            return (self._last_req_idx, self._req_gen)

    def has_pending_seek(self) -> bool:
        with self._lock:
            return self._req_idx is not None or self._pending_seek is not None

    def request(self, frame_idx: int, *, exact: bool = True) -> bool:
        target = max(0, int(frame_idx))
        with self._lock:
            if self._closed:
                return False
            if self._total_frames > 0:
                target = min(target, self._total_frames - 1)
            self._req_gen += 1
            self._req_idx = target
            self._last_req_idx = target
            self._req_exact = bool(exact)
            self._idle_step_origin = None
            if exact and self._draft_preview is not None and self._draft_preview[0] == target:
                self._draft_preview = None
            hit = target in self._cache
            self._cv.notify_all()
            return hit

    def set_playing(self, playing: bool, cursor: int = 0) -> None:
        cur = max(0, int(cursor))
        with self._lock:
            self._playing = bool(playing)
            self._play_cursor = cur
            if self._playing:
                self._req_idx = None
                self._pending_seek = None
                self._idle_step_origin = None
            self._cv.notify_all()

    def update_play_cursor(self, cursor: int) -> None:
        cur = max(0, int(cursor))
        with self._lock:
            self._play_cursor = cur
            if cur in self._cache:
                self._pending_seek = None
            self._cv.notify_all()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._req_gen += 1
            self._cv.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.5)

    def _emit(
        self, frame_idx: int, bgr: Any, vw: int, vh: int, exact: bool
    ) -> None:
        cb = self._on_frame
        if cb is None:
            return
        try:
            cb(int(frame_idx), bgr, int(vw), int(vh), bool(exact))
        except Exception:
            pass

    def _worker(self) -> None:
        player = Playback(
            hwaccel=self._hwaccel,
            max_size=self._max_size,
            draft_max_size=self._draft_max_size,
        )
        try:
            player.open(self._path)
            with self._lock:
                self._width = player.source_width
                self._height = player.source_height
                self._total_frames = player.total_frames
                self._fps = player.fps
                self._backend = player.backend
                self._opened = True
                if self._req_idx is not None and self._total_frames > 0:
                    self._req_idx = min(self._req_idx, self._total_frames - 1)
                    self._last_req_idx = self._req_idx
                elif self._total_frames > 0:
                    self._last_req_idx = min(self._last_req_idx, self._total_frames - 1)
                self._cv.notify_all()
        except Exception as exc:
            with self._lock:
                self._open_error = exc
                self._opened = True
                self._cv.notify_all()
            player.close()
            return

        vw, vh = player.source_width, player.source_height
        total = max(0, player.total_frames)

        try:
            while True:
                with self._lock:
                    while not self._closed:
                        has_req = self._req_idx is not None
                        need_play = (
                            self._playing
                            and total > 0
                            and self._next_play_missing(total) is not None
                        )
                        has_step_prefetch = (
                            not has_req
                            and not self._playing
                            and self._idle_step_origin is not None
                            and total > 0
                        )
                        if has_req or need_play or has_step_prefetch:
                            break
                        self._cv.wait(timeout=0.2)
                    if self._closed:
                        break

                    req_idx = self._req_idx
                    req_exact = self._req_exact
                    req_gen = self._req_gen
                    playing = self._playing
                    play_cursor = self._play_cursor
                    step_origin = self._idle_step_origin
                    if req_idx is not None:
                        self._req_idx = None

                # 1. Serve explicit seek / step request (highest priority).
                if req_idx is not None:
                    self._handle_request(player, req_idx, req_exact, req_gen, vw, vh, total)
                    continue

                # 2. Sequential playback buffer fill.
                if playing and total > 0:
                    self._fill_play_buffer(player, play_cursor, total, vw, vh)
                    continue

                # 3. Idle +1/+2 step-ahead prefetch right after exact pause/stop.
                if step_origin is not None and total > 0:
                    self._prefetch_steps(player, step_origin, total, vw, vh)
                    with self._lock:
                        if self._idle_step_origin == step_origin:
                            self._idle_step_origin = None
        finally:
            player.close()

    def _aborted(self, gen: int) -> bool:
        with self._lock:
            return self._closed or self._req_gen != gen

    def _next_play_missing(self, total: int) -> int | None:
        end = min(total, self._play_cursor + self._prefetch_limit)
        for idx in range(self._play_cursor, end):
            if idx not in self._cache:
                return idx
        return None

    def _handle_request(
        self,
        player: Playback,
        target: int,
        exact: bool,
        gen: int,
        vw: int,
        vh: int,
        total: int,
    ) -> None:
        if total > 0:
            target = max(0, min(target, total - 1))

        # Fast cache hit for exact frame.
        cached = self.get_cached(target, allow_draft=False)
        if cached is not None:
            bgr, cvw, cvh = cached
            if not self._aborted(gen):
                self._emit(target, bgr, cvw, cvh, True)
                with self._lock:
                    if not self._playing and self._req_gen == gen:
                        self._idle_step_origin = target
            return

        with self._lock:
            self._pending_seek = target

        try:
            res = player.seek(
                target,
                draft=not exact,
                should_abort=lambda: self._aborted(gen),
            )
        finally:
            with self._lock:
                if self._pending_seek == target:
                    self._pending_seek = None

        if res is None or self._aborted(gen):
            return

        decoded_idx, bgr, is_exact = res
        # Never cache a mismatched draft under `target`; cache true exact frames & HISTORY.
        if is_exact and decoded_idx == target:
            for h_idx, h_bgr in player.recent_frames:
                self._put_exact(h_idx, h_bgr, vw, vh)
            self._put_exact(decoded_idx, bgr, vw, vh)
            if not self._aborted(gen):
                self._emit(decoded_idx, bgr, vw, vh, True)
                with self._lock:
                    if not self._playing and self._req_gen == gen:
                        self._idle_step_origin = decoded_idx
        elif not exact:
            # Store actual decoded keyframe under its true index only if high-res, not in draft size.
            if (
                player.max_size == player.draft_max_size
                and decoded_idx >= 0
            ):
                self._put_exact(decoded_idx, bgr, vw, vh)
            with self._lock:
                if self._req_gen == gen and not self._playing:
                    self._draft_preview = (target, bgr, vw, vh)
            if not self._aborted(gen):
                self._emit(target, bgr, vw, vh, False)
        else:
            # Exact decode landed on nearest available frame (e.g. truncated EOF).
            for h_idx, h_bgr in player.recent_frames:
                self._put_exact(h_idx, h_bgr, vw, vh)
            self._put_exact(decoded_idx, bgr, vw, vh)
            if decoded_idx != target and (total <= 0 or target >= total - 2):
                self._put_exact(target, bgr, vw, vh)
            if not self._aborted(gen):
                self._emit(decoded_idx, bgr, vw, vh, True)
                with self._lock:
                    if not self._playing and self._req_gen == gen:
                        self._idle_step_origin = decoded_idx

    def _fill_play_buffer(
        self,
        player: Playback,
        cursor: int,
        total: int,
        vw: int,
        vh: int,
    ) -> None:
        while True:
            with self._lock:
                if self._closed or not self._playing or self._req_idx is not None:
                    return
                cursor = self._play_cursor
                target = self._next_play_missing(total)
                if target is None:
                    self._pending_seek = None
                    return
                gen = self._req_gen

            need_seek = (
                player._next is None
                or target < player._next
                or target - player._next > _FORWARD_WINDOW
            )
            if need_seek:
                with self._lock:
                    self._pending_seek = target
                res = player.seek(
                    target,
                    draft=False,
                    should_abort=lambda: self._closed or not self._playing or self._req_gen != gen,
                )
                with self._lock:
                    if self._pending_seek == target:
                        self._pending_seek = None
                if res is None:
                    time.sleep(0.005)
                    return
                d_idx, bgr, _ = res
                for h_idx, h_bgr in player.recent_frames:
                    self._put_exact(h_idx, h_bgr, vw, vh)
                self._put_exact(d_idx, bgr, vw, vh)
                if d_idx >= cursor and d_idx == cursor:
                    self._emit(d_idx, bgr, vw, vh, True)
            else:
                while player._next is not None and player._next <= target:
                    item = player.read_next_fast(
                        should_abort=lambda: self._closed or not self._playing or self._req_gen != gen
                    )
                    if item is None:
                        return
                    d_idx, bgr = item
                    self._put_exact(d_idx, bgr, vw, vh)
                    if d_idx >= target:
                        break

    def _prefetch_steps(
        self,
        player: Playback,
        origin: int,
        total: int,
        vw: int,
        vh: int,
    ) -> None:
        with self._lock:
            gen = self._req_gen
        # Only cheap sequential forward steps when decoder sits right at origin + 1.
        if player._next != origin + 1:
            return
        limit = min(total, origin + 1 + _STEP_PREFETCH)
        while player._next is not None and player._next < limit:
            with self._lock:
                if self._closed or self._playing or self._req_gen != gen or self._req_idx is not None:
                    return
                nxt = player._next
                if nxt in self._cache:
                    # Still need decoder to advance if we want nxt + 1, unless all in cache.
                    if all(k in self._cache for k in range(nxt, limit)):
                        return
            item = player.read_next_fast(
                should_abort=lambda: self._aborted(gen)
            )
            if item is None:
                return
            d_idx, bgr = item
            self._put_exact(d_idx, bgr, vw, vh)
