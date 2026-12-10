"""QiroOCR Web Studio server tests: chunked upload, config, preview, OCR, and TTL purge."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qiroocr.web.server import start_server  # noqa: E402
from qiroocr.web.store import WebStore  # noqa: E402


def _make_sample_mp4(path: Path, width: int = 640, height: int = 360, frames: int = 50, fps: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for idx in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            if 10 <= idx <= 40:
                img[height - 80:height - 30, 120:width - 120] = 240
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _req(url: str, method: str = "GET", body: bytes | dict | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    data: bytes | None = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, dict(resp.headers), resp.read()


def test_web_upload_config_frame_and_ttl_purge(tmp_path: Path) -> None:
    sample_mp4 = tmp_path / "sample_ep.mp4"
    _make_sample_mp4(sample_mp4)
    raw_bytes = sample_mp4.read_bytes()

    data_dir = tmp_path / "web_data"
    httpd, store, manager = start_server("127.0.0.1", 0, data_dir, janitor_interval_s=30.0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    try:
        # 1. HTML and health
        st, _h, body = _req(f"{base}/")
        assert st == 200
        assert b"QiroOCR Web Studio" in body

        st, _h, body = _req(f"{base}/api/health")
        assert st == 200
        health = json.loads(body)
        assert health["ok"] is True
        assert health["disk"]["free_gb"] > 0

        # 2. Mask Gemini secret on config save
        st, _h, body = _req(f"{base}/api/config", method="PUT", body={
            "global": {"engine": "paddle", "lang": "es"},
            "signs": {"enabled": True, "time_mode": "custom", "time_start": "00:01:00", "time_end": "00:20:00"},
            "retention": {"video_ttl_hours": 2.5},
            "gemini": {"enabled": True, "api_key": "AIzaSecretTest123456"},
        })
        assert st == 200
        cfg_ui = json.loads(body)
        assert cfg_ui["global"]["engine"] == "paddle"
        assert cfg_ui["signs"]["enabled"] is True
        assert cfg_ui["retention"]["video_ttl_hours"] == 2.5
        assert cfg_ui["gemini"]["has_api_key"] is True
        assert cfg_ui["gemini"]["api_key"] == ""
        assert "AIzaSecretTest" not in body.decode("utf-8")
        assert store.load_config_raw()["gemini"]["api_key"] == "AIzaSecretTest123456"

        # Updating another setting keeps the existing secret
        st, _h, body = _req(f"{base}/api/config", method="PUT", body={"global": {"lang": "ch"}})
        assert store.load_config_raw()["gemini"]["api_key"] == "AIzaSecretTest123456"

        # 3. Chunked upload (2 chunks) + complete + JPEG frame
        st, _h, body = _req(f"{base}/api/uploads/init", method="POST", body={
            "filename": "Episode_01 [1080p].mp4",
            "size": len(raw_bytes),
        })
        assert st == 201
        uid = json.loads(body)["upload_id"]
        mid = len(raw_bytes) // 2
        _req(f"{base}/api/uploads/{uid}/chunk?offset=0", method="PUT", body=raw_bytes[:mid])
        _req(f"{base}/api/uploads/{uid}/chunk?offset={mid}", method="PUT", body=raw_bytes[mid:])
        st, _h, body = _req(f"{base}/api/uploads/{uid}/complete", method="POST", body={})
        assert st == 200
        job = json.loads(body)["job"]
        jid = job["id"]
        assert job["video"]["width"] == 640
        assert job["video"]["height"] == 360
        assert not job["video_deleted"]

        st, hdrs, jpg = _req(f"{base}/api/jobs/{jid}/frame?t=0.8")
        assert st == 200
        assert jpg[:2] == b"\xff\xd8"
        assert hdrs.get("X-Video-Width") == "640"

        # 4. Simulate generated .ass + verify download + video TTL expiry
        jdir = store.job_dir(jid)
        ass_name = f"{job['stem']}.ass"
        (jdir / ass_name).write_text(
            "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:00.40,0:00:01.60,Dialogues,,0,0,0,,Test line\n",
            encoding="utf-8-sig",
        )
        raw_job = store.load_job(jid)
        raw_job["status"] = "completed"
        raw_job["ass_file"] = ass_name
        raw_job["video_expires_at"] = time.time() - 5.0
        store.save_job(raw_job)

        st, _h, body = _req(f"{base}/api/maintenance/purge-videos", method="POST", body={})
        assert st == 200
        purge_res = json.loads(body)
        assert purge_res["deleted_videos"] == 1

        after_job = store.load_job(jid)
        assert after_job["video_deleted"] is True
        assert not (jdir / after_job["video_file"]).exists()

        # Even after video cleanup, the .ass file remains downloadable and previewable.
        st, hdrs, ass_bytes = _req(f"{base}/api/jobs/{jid}/download/ass")
        assert st == 200
        assert "Test line" in ass_bytes.decode("utf-8-sig")
        assert "attachment" in hdrs.get("Content-Disposition", "")

        st, _h, prev_bytes = _req(f"{base}/api/jobs/{jid}/preview")
        assert st == 200
        assert json.loads(prev_bytes)["lines"][0]["text"] == "Test line"
    finally:
        manager.stop()
        httpd.shutdown()
        httpd.server_close()


def test_web_module_entrypoint_help() -> None:
    import subprocess
    res = subprocess.run(
        [sys.executable, "-m", "qiroocr.web", "--help"],
        cwd=str(ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0
    assert "--data-dir" in res.stdout


def test_job_runner_end_to_end_tiny_video(tmp_path: Path) -> None:
    """Run the real QiroOCR Web subprocess on a small synthetic clip."""
    sample_mp4 = tmp_path / "ep_synthetic.mp4"
    _make_sample_mp4(sample_mp4, width=640, height=360, frames=35, fps=25)
    raw_bytes = sample_mp4.read_bytes()

    data_dir = tmp_path / "web_data"
    httpd, store, manager = start_server("127.0.0.1", 0, data_dir, janitor_interval_s=30.0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    try:
        uid = json.loads(_req(f"{base}/api/uploads/init", method="POST", body={
            "filename": "ep_synthetic.mp4",
            "size": len(raw_bytes),
        })[2])["upload_id"]
        _req(f"{base}/api/uploads/{uid}/chunk?offset=0", method="PUT", body=raw_bytes)
        job = json.loads(_req(f"{base}/api/uploads/{uid}/complete", method="POST", body={})[2])["job"]
        jid = job["id"]

        _req(f"{base}/api/jobs/{jid}/start", method="POST", body={
            "config": {
                "global": {"engine": "fast", "device": "cpu", "ocr_backend": "onnx", "fast_lens_mode": "offline"},
                "validation": {"enabled": True, "backend": "qirojudge", "selective": True, "selective_mode": "flash"},
                "signs": {"enabled": False},
            },
            "video_ttl_hours": 4.0,
        })

        deadline = time.monotonic() + 60.0
        cur = {}
        while time.monotonic() < deadline:
            cur = json.loads(_req(f"{base}/api/jobs/{jid}")[2])
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.4)
        assert cur["status"] == "completed", cur
        assert cur["has_ass"] is True
        assert cur["has_srt"] is True
        st, _h, ass_bytes = _req(f"{base}/api/jobs/{jid}/download/ass")
        assert st == 200
        assert "[V4+ Styles]" in ass_bytes.decode("utf-8-sig")
    finally:
        manager.stop()
        httpd.shutdown()
        httpd.server_close()
