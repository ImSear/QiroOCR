"""Lightweight HTTP server for QiroOCR Web Studio."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from qiroocr.web.store import WebStore, parse_ass_preview
from qiroocr.web.worker import JobManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _read_system_stats() -> dict[str, Any]:
    mem_total_gb = 0.0
    mem_avail_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
            elif line.startswith("MemAvailable:"):
                mem_avail_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        pass
    return {
        "cpu_count": os.cpu_count() or 1,
        "mem_total_gb": mem_total_gb,
        "mem_avail_gb": mem_avail_gb,
        "platform": sys.platform,
    }


def extract_frame_jpeg(video_path: Path, t_seconds: float, cache_dir: Path | None = None) -> tuple[bytes, int, int, float]:
    """Extract a JPEG frame at ``t_seconds`` returning `(jpg_bytes, video_w, video_h, actual_t)`."""
    import av
    import cv2

    t_req = max(0.0, float(t_seconds))
    if cache_dir is not None:
        bucket = round(t_req * 2) / 2.0
        cached = cache_dir / f"frame_cache_{int(bucket * 1000)}.jpg"
        meta_p = cache_dir / f"frame_cache_{int(bucket * 1000)}.json"
        if cached.is_file() and meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            return cached.read_bytes(), int(meta["w"]), int(meta["h"]), float(meta["t"])

    with av.open(str(video_path)) as c:
        vs = next((s for s in c.streams if s.type == "video"), None)
        if vs is None:
            raise ValueError("The file does not contain a video stream.")
        vw = int(vs.codec_context.width or 1920)
        vh = int(vs.codec_context.height or 1080)
        tb = float(vs.time_base)
        dur = float(vs.duration * vs.time_base) if vs.duration and vs.time_base else (float(c.duration / av.time_base) if c.duration else 0.0)
        if dur > 0:
            t_req = min(t_req, max(0.0, dur - 0.05))
        if t_req > 0 and tb > 0:
            c.seek(int(t_req / tb), stream=vs, backward=True, any_frame=False)
        chosen = None
        actual_t = t_req
        for frame in c.decode(vs):
            chosen = frame
            if frame.pts is not None:
                actual_t = float(frame.pts * vs.time_base)
                if actual_t + 0.02 >= t_req:
                    break
        if chosen is None:
            c.seek(0, stream=vs, backward=True, any_frame=False)
            chosen = next(c.decode(vs))
            actual_t = float(chosen.pts * vs.time_base) if chosen.pts is not None else 0.0
        bgr = chosen.to_ndarray(format="bgr24")

    if vw > 1280:
        scale = 1280.0 / float(vw)
        bgr = cv2.resize(bgr, (1280, max(2, int(round(vh * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        raise RuntimeError("Could not encode the frame as JPEG.")
    jpg = bytes(buf)
    if cache_dir is not None:
        bucket = round(max(0.0, float(t_seconds)) * 2) / 2.0
        (cache_dir / f"frame_cache_{int(bucket * 1000)}.jpg").write_bytes(jpg)
        (cache_dir / f"frame_cache_{int(bucket * 1000)}.json").write_text(
            json.dumps({"w": vw, "h": vh, "t": round(actual_t, 3)}),
            encoding="utf-8",
        )
    return jpg, vw, vh, round(actual_t, 3)


def make_handler(store: WebStore, manager: JobManager):
    """Build an HTTP request handler bound to a `WebStore` and `JobManager`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_bytes(self, status: int, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > 8 * 1024 * 1024:
                raise ValueError("JSON request body is too large.")
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, FileNotFoundError):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif isinstance(exc, (ValueError, json.JSONDecodeError)):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            elif isinstance(exc, RuntimeError):
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            else:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_GET(self) -> None:
            try:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path in ("/", "/index.html"):
                    html_path = STATIC_DIR / "index.html"
                    self._send_bytes(HTTPStatus.OK, html_path.read_bytes(), "text/html; charset=utf-8")
                    return

                if path == "/api/health":
                    self._send_json(HTTPStatus.OK, {
                        "ok": True,
                        "system": _read_system_stats(),
                        "disk": store.disk_status(),
                        "worker": manager.status_summary(),
                        "retention": store.retention(),
                    })
                    return

                if path == "/api/config":
                    self._send_json(HTTPStatus.OK, store.get_config_for_ui())
                    return

                if path == "/api/jobs":
                    self._send_json(HTTPStatus.OK, {"jobs": store.list_jobs()})
                    return

                m_job = re.fullmatch(r"/api/jobs/([^/]+)", path)
                if m_job:
                    job = store.load_job(m_job.group(1))
                    self._send_json(HTTPStatus.OK, store.enrich_job(job))
                    return

                m_frame = re.fullmatch(r"/api/jobs/([^/]+)/frame", path)
                if m_frame:
                    jid = m_frame.group(1)
                    job = store.load_job(jid)
                    if job.get("video_deleted"):
                        raise FileNotFoundError("Video has already been deleted.")
                    jdir = store.job_dir(jid)
                    vpath = jdir / str(job["video_file"])
                    if not vpath.is_file():
                        raise FileNotFoundError("Video file is unavailable.")
                    t = float((qs.get("t") or ["0"])[0])
                    jpg, vw, vh, actual_t = extract_frame_jpeg(vpath, t, cache_dir=jdir)
                    self._send_bytes(
                        HTTPStatus.OK,
                        jpg,
                        "image/jpeg",
                        {
                            "X-Video-Width": str(vw),
                            "X-Video-Height": str(vh),
                            "X-Frame-Time": str(actual_t),
                        },
                    )
                    return

                m_prev = re.fullmatch(r"/api/jobs/([^/]+)/preview", path)
                if m_prev:
                    jid = m_prev.group(1)
                    job = store.load_job(jid)
                    jdir = store.job_dir(jid)
                    sub_json = jdir / "subtitles.json"
                    if sub_json.is_file():
                        data = json.loads(sub_json.read_text(encoding="utf-8"))
                        lines = data.get("lines", [])
                    elif job.get("ass_file"):
                        lines = parse_ass_preview(jdir / job["ass_file"])
                    else:
                        lines = []
                    self._send_json(HTTPStatus.OK, {"job_id": jid, "total": len(lines), "lines": lines})
                    return

                m_dl = re.fullmatch(r"/api/jobs/([^/]+)/download/(ass|srt)", path)
                if m_dl:
                    jid, ext = m_dl.group(1), m_dl.group(2)
                    job = store.load_job(jid)
                    jdir = store.job_dir(jid)
                    fname = job.get(f"{ext}_file")
                    if not fname:
                        raise FileNotFoundError(f"No .{ext} file generated for this job.")
                    fpath = jdir / fname
                    if not fpath.is_file():
                        raise FileNotFoundError(f".{ext} file not found on disk.")
                    data = fpath.read_bytes()
                    quoted = urllib.parse.quote(fname)
                    self._send_bytes(
                        HTTPStatus.OK,
                        data,
                        "text/plain; charset=utf-8",
                        {
                            "Content-Disposition": f"attachment; filename=\"{fname}\"; filename*=UTF-8''{quoted}",
                        },
                    )
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_POST(self) -> None:
            try:
                path = urllib.parse.urlparse(self.path).path

                if path == "/api/presets":
                    presets = store.save_preset(self._read_json())
                    self._send_json(HTTPStatus.OK, {"presets": presets})
                    return

                if path == "/api/uploads/init":
                    body = self._read_json()
                    meta = store.init_upload(str(body.get("filename") or "video.mp4"), int(body.get("size") or 0))
                    self._send_json(HTTPStatus.CREATED, meta)
                    return

                m_comp = re.fullmatch(r"/api/uploads/([^/]+)/complete", path)
                if m_comp:
                    job = store.complete_upload(m_comp.group(1))
                    self._send_json(HTTPStatus.OK, {"job": job})
                    return

                m_start = re.fullmatch(r"/api/jobs/([^/]+)/start", path)
                if m_start:
                    job = manager.enqueue(m_start.group(1), self._read_json())
                    self._send_json(HTTPStatus.OK, {"job": job})
                    return

                m_cancel = re.fullmatch(r"/api/jobs/([^/]+)/cancel", path)
                if m_cancel:
                    job = manager.cancel(m_cancel.group(1))
                    self._send_json(HTTPStatus.OK, {"job": job})
                    return

                if path == "/api/maintenance/purge-videos":
                    res = store.purge_expired_videos()
                    self._send_json(HTTPStatus.OK, {**res, "disk": store.disk_status()})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_PUT(self) -> None:
            try:
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                qs = urllib.parse.parse_qs(parsed.query)

                if path == "/api/config":
                    updated = store.update_config_from_ui(self._read_json())
                    self._send_json(HTTPStatus.OK, updated)
                    return

                m_chunk = re.fullmatch(r"/api/uploads/([^/]+)/chunk", path)
                if m_chunk:
                    uid = m_chunk.group(1)
                    offset = int((qs.get("offset") or ["0"])[0])
                    length = int(self.headers.get("Content-Length") or 0)
                    meta = store.write_chunk(uid, offset, self.rfile, length)
                    self._send_json(HTTPStatus.OK, meta)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_DELETE(self) -> None:
            try:
                path = urllib.parse.urlparse(self.path).path

                m_preset = re.fullmatch(r"/api/presets/([^/]+)", path)
                if m_preset:
                    presets = store.delete_preset(urllib.parse.unquote(m_preset.group(1)))
                    self._send_json(HTTPStatus.OK, {"presets": presets})
                    return

                m_up = re.fullmatch(r"/api/uploads/([^/]+)", path)
                if m_up:
                    store.abort_upload(m_up.group(1))
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return

                m_jvid = re.fullmatch(r"/api/jobs/([^/]+)/video", path)
                if m_jvid:
                    job = store.delete_job_video(m_jvid.group(1), reason="manual")
                    self._send_json(HTTPStatus.OK, {"job": job, "disk": store.disk_status()})
                    return

                m_job = re.fullmatch(r"/api/jobs/([^/]+)", path)
                if m_job:
                    store.delete_job(m_job.group(1))
                    self._send_json(HTTPStatus.OK, {"ok": True, "disk": store.disk_status()})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})
            except Exception as exc:
                self._handle_error(exc)

    return Handler


def start_server(
    host: str = "127.0.0.1",
    port: int = 4790,
    data_dir: Path | str = "data/web",
    *,
    janitor_interval_s: float = 60.0,
) -> tuple[ThreadingHTTPServer, WebStore, JobManager]:
    """Create and start the HTTP server together with the job manager and TTL janitor."""
    store = WebStore(Path(data_dir))
    manager = JobManager(store, janitor_interval_s=janitor_interval_s)
    manager.start()
    httpd = ThreadingHTTPServer((host, int(port)), make_handler(store, manager))
    httpd.daemon_threads = True
    return httpd, store, manager


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QiroOCR Web Studio server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4790)
    ap.add_argument("--data-dir", default="web_data")
    args = ap.parse_args(argv)

    httpd, _store, manager = start_server(args.host, args.port, Path(args.data_dir))
    print(f"QiroOCR Web Studio listening on http://{args.host}:{httpd.server_port} (data={Path(args.data_dir).resolve()})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
