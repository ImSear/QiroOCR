"""Persistent storage, chunked uploads, and automatic video TTL cleanup."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qiroocr.config import AppConfig, DEFAULTS, _deep_merge
from qiroocr.models import Preset, StyleSpec, Zone, new_id, parse_time

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,40}$")
ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".flv"}
DEFAULT_RETENTION: dict[str, Any] = {
    "video_ttl_hours": 3.0,
    "result_ttl_days": 14.0,
    "min_free_disk_gb": 1.5,
    "delete_video_on_cancel": False,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_safe_id(value: str) -> bool:
    return bool(SAFE_ID_RE.fullmatch(str(value or "")))


def sanitize_filename(name: str) -> str:
    base = Path(str(name or "video.mp4").replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._()\-\s]", "_", base).strip(" ._")
    if not cleaned:
        cleaned = "video.mp4"
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        cleaned = f"{cleaned}.mp4"
    return cleaned[:160]


def default_presets() -> list[Preset]:
    """Starter presets ready to auto-scale to any video resolution."""
    return [
        Preset(
            id="web_std_4k",
            name="Standard 16:9 (Auto-scale)",
            video_width=3840,
            video_height=2160,
            zones=[
                Zone(
                    id="z_std_dlg",
                    name="Dialogues",
                    x=640,
                    y=1780,
                    w=2560,
                    h=320,
                    color="#38ef7d",
                    enabled=True,
                    use_global_time=True,
                    time_start="00:00:00",
                    time_end="",
                    style=StyleSpec(name="Dialogues", font="CTMercurius-Medium", size=54, margin_v=80),
                )
            ],
            sign_style=StyleSpec(name="Names", font="Bebas Neue", size=58, margin_v=40),
        ),
        Preset(
            id="web_cine_235",
            name="Letterbox / Cinema 2.35:1",
            video_width=3840,
            video_height=2160,
            zones=[
                Zone(
                    id="z_cine_dlg",
                    name="Dialogues",
                    x=644,
                    y=1625,
                    w=2458,
                    h=260,
                    color="#f0b429",
                    enabled=True,
                    use_global_time=True,
                    time_start="00:00:00",
                    time_end="",
                    style=StyleSpec(name="Dialogues", font="CTMercurius-Medium", size=52, margin_v=140),
                )
            ],
            sign_style=StyleSpec(name="Names", font="Bebas Neue", size=58, margin_v=40),
        ),
    ]


def web_config_defaults() -> dict[str, Any]:
    """Default configuration optimized for CPU servers without hiding advanced options."""
    data = copy.deepcopy(DEFAULTS)
    data["global"].update({
        "engine": "fast",
        "device": "cpu",
        "use_gpu": False,
        "perf_profile": "balanced",
        "ocr_backend": "onnx",
        "ocr_onnx_device": "cpu",
        "fast_lens_mode": "offline",
        "fast_lens_workers": 0,
        "fast_split_changes": True,
        "speed_prefetch8": True,
        "speed_reuse_kernels": True,
        "speed_reuse_ocr": True,
    })
    data["validation"].update({
        "enabled": True,
        "backend": "qirojudge",
        "selective": True,
        "selective_mode": "flash",
        "reject_scene_noise": True,
        "auto_start": False,
        "skip_confident": False,
        "simple_samples": 3,
    })
    data["output"].update({
        "save_in_video_dir": False,
        "write_ass": True,
        "write_srt": True,
        "autosave_session": False,
    })
    data["retention"] = copy.deepcopy(DEFAULT_RETENTION)
    return data


def _mask_secret(raw: str) -> str:
    val = str(raw or "").strip()
    if not val:
        return ""
    if len(val) <= 6:
        return "••••••"
    return f"••••{val[-4:]}"


def sanitize_config_for_ui(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Return UI-safe configuration without exposing API keys in plaintext."""
    out = copy.deepcopy(cfg_dict)
    gem = out.setdefault("gemini", {})
    raw_key = str(gem.pop("api_key", "") or "").strip()
    gem["has_api_key"] = bool(raw_key)
    gem["api_key_masked"] = _mask_secret(raw_key)
    gem["api_key"] = ""
    return out


def merge_ui_config(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Apply UI updates while keeping stored secrets unless replaced or cleared."""
    merged = _deep_merge(existing, incoming or {})
    old_key = str((existing.get("gemini") or {}).get("api_key", "") or "").strip()
    inc_gem = (incoming or {}).get("gemini") or {}
    merged_gem = merged.setdefault("gemini", {})
    if inc_gem.get("clear_api_key"):
        merged_gem["api_key"] = ""
    elif isinstance(inc_gem.get("api_key"), str) and inc_gem["api_key"].strip() and not inc_gem["api_key"].strip().startswith("••••"):
        merged_gem["api_key"] = inc_gem["api_key"].strip()
    else:
        merged_gem["api_key"] = old_key
    for transient in ("clear_api_key", "has_api_key", "api_key_masked"):
        merged_gem.pop(transient, None)
    merged["retention"] = _clamp_retention(_deep_merge(DEFAULT_RETENTION, merged.get("retention") or {}))
    return merged


def _clamp_retention(ret: dict[str, Any]) -> dict[str, Any]:
    return {
        "video_ttl_hours": round(min(72.0, max(0.05, float(ret.get("video_ttl_hours", 3.0) or 3.0))), 2),
        "result_ttl_days": round(min(365.0, max(1.0, float(ret.get("result_ttl_days", 14.0) or 14.0))), 1),
        "min_free_disk_gb": round(min(50.0, max(0.2, float(ret.get("min_free_disk_gb", 1.5) or 1.5))), 2),
        "delete_video_on_cancel": bool(ret.get("delete_video_on_cancel", False)),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def probe_video_meta(video_path: Path) -> dict[str, Any]:
    """Read resolution, FPS, duration, and codec with PyAV without full decode."""
    import av

    width, height, fps, dur_s, num_frames, codec = 1920, 1080, 25.0, 0.0, 0, "unknown"
    with av.open(str(video_path)) as c:
        vs = next((s for s in c.streams if s.type == "video"), None)
        if vs is not None:
            width = int(vs.codec_context.width or 1920)
            height = int(vs.codec_context.height or 1080)
            codec = str(getattr(vs.codec_context, "name", None) or "unknown")
            rate = vs.average_rate or vs.guessed_rate or vs.base_rate
            if rate:
                fps = float(rate)
            num_frames = int(vs.frames or 0)
            if vs.duration is not None and vs.time_base:
                dur_s = float(vs.duration * vs.time_base)
        if dur_s <= 0 and c.duration:
            dur_s = float(c.duration / av.time_base)
    if num_frames <= 0 and dur_s > 0:
        num_frames = int(round(dur_s * fps))
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_s": round(max(0.0, dur_s), 3),
        "num_frames": num_frames,
        "codec": codec,
        "size_bytes": int(video_path.stat().st_size),
    }


def parse_ass_preview(ass_path: Path, limit: int = 2000) -> list[dict[str, Any]]:
    """Convert .ass dialogue events into structured rows for browser preview."""
    if not ass_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    lines = ass_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    for idx, raw in enumerate(lines):
        if not raw.startswith("Dialogue:"):
            continue
        fields = raw.split(":", 1)[1].split(",", 9)
        if len(fields) != 10:
            continue
        style = fields[3].strip()
        text = fields[9].replace("\\N", "\n")
        clean_text = re.sub(r"\{[^}]*\}", "", text).strip()
        rows.append({
            "index": len(rows) + 1,
            "start": fields[1].strip(),
            "end": fields[2].strip(),
            "start_s": round(parse_time(fields[1].strip()), 3),
            "end_s": round(parse_time(fields[2].strip()), 3),
            "style": style,
            "kind": "sign" if style.lower() in ("names", "titles", "signs", "cartel", "carteles") or "\\pos(" in fields[9] else "dialogue",
            "text": clean_text,
        })
        if len(rows) >= limit:
            break
    return rows


class WebStore:
    """Manage configuration, presets, chunked uploads, jobs, and TTL purging."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.jobs_dir = self.data_dir / "jobs"
        self.config_path = self.data_dir / "config.json"
        self._lock = threading.RLock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_config()

    def _ensure_config(self) -> None:
        with self._lock:
            if not self.config_path.exists():
                cfg_data = web_config_defaults()
                presets = default_presets()
                app_cfg = AppConfig(cfg_data, presets, path=self.config_path)
                app_cfg.data["active_preset_id"] = presets[0].id
                _atomic_write_json(self.config_path, app_cfg.to_dict())

    def load_config_raw(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_config()
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = {}
            merged = _deep_merge(web_config_defaults(), raw)
            if not merged.get("presets"):
                merged["presets"] = [p.to_dict() for p in default_presets()]
                merged["active_preset_id"] = merged["presets"][0]["id"]
            merged["retention"] = _clamp_retention(merged.get("retention") or {})
            return merged

    def save_config_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            merged = _deep_merge(web_config_defaults(), payload)
            merged["retention"] = _clamp_retention(merged.get("retention") or {})
            _atomic_write_json(self.config_path, merged)
            return merged

    def get_config_for_ui(self) -> dict[str, Any]:
        return sanitize_config_for_ui(self.load_config_raw())

    def update_config_from_ui(self, incoming: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cur = self.load_config_raw()
            updated = merge_ui_config(cur, incoming)
            return sanitize_config_for_ui(self.save_config_raw(updated))

    def save_preset(self, preset_dict: dict[str, Any]) -> list[dict[str, Any]]:
        with self._lock:
            cfg = self.load_config_raw()
            preset = Preset.from_dict(preset_dict)
            presets = [Preset.from_dict(p) for p in cfg.get("presets", [])]
            replaced = False
            for idx, existing in enumerate(presets):
                if existing.id == preset.id:
                    presets[idx] = preset
                    replaced = True
                    break
            if not replaced:
                presets.append(preset)
            cfg["presets"] = [p.to_dict() for p in presets]
            cfg["active_preset_id"] = preset.id
            self.save_config_raw(cfg)
            return cfg["presets"]

    def delete_preset(self, preset_id: str) -> list[dict[str, Any]]:
        with self._lock:
            cfg = self.load_config_raw()
            presets = [p for p in cfg.get("presets", []) if p.get("id") != preset_id]
            if not presets:
                presets = [p.to_dict() for p in default_presets()]
            cfg["presets"] = presets
            if cfg.get("active_preset_id") == preset_id:
                cfg["active_preset_id"] = presets[0]["id"]
            self.save_config_raw(cfg)
            return presets

    def retention(self) -> dict[str, Any]:
        return _clamp_retention(self.load_config_raw().get("retention") or DEFAULT_RETENTION)

    def disk_status(self) -> dict[str, Any]:
        usage = shutil.disk_usage(self.data_dir)
        return {
            "total_gb": round(usage.total / (1024 ** 3), 2),
            "used_gb": round(usage.used / (1024 ** 3), 2),
            "free_gb": round(usage.free / (1024 ** 3), 2),
            "free_bytes": int(usage.free),
        }

    # ── Chunked uploads ──────────────────────────────────────────────────────
    def init_upload(self, filename: str, total_bytes: int) -> dict[str, Any]:
        if total_bytes <= 0:
            raise ValueError("File is empty or has an invalid size.")
        self.purge_expired_videos()
        ret = self.retention()
        disk = self.disk_status()
        min_free_bytes = int(float(ret["min_free_disk_gb"]) * (1024 ** 3))
        if disk["free_bytes"] - total_bytes < min_free_bytes:
            need_gb = round(total_bytes / (1024 ** 3), 2)
            raise RuntimeError(
                f"Insufficient disk space: {disk['free_gb']} GB free, "
                f"video={need_gb} GB and minimum reserve={ret['min_free_disk_gb']} GB."
            )
        clean_name = sanitize_filename(filename)
        upload_id = uuid.uuid4().hex[:16]
        up_dir = self.uploads_dir / upload_id
        up_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "upload_id": upload_id,
            "filename": clean_name,
            "total_bytes": int(total_bytes),
            "received_bytes": 0,
            "created_at": utc_now_iso(),
            "created_ts": time.time(),
        }
        part_path = up_dir / "upload.part"
        part_path.write_bytes(b"")
        _atomic_write_json(up_dir / "meta.json", meta)
        return meta

    def write_chunk(self, upload_id: str, offset: int, stream: Any, content_length: int) -> dict[str, Any]:
        if not is_safe_id(upload_id):
            raise ValueError("Invalid upload ID.")
        up_dir = self.uploads_dir / upload_id
        meta_path = up_dir / "meta.json"
        part_path = up_dir / "upload.part"
        if not meta_path.is_file() or not part_path.is_file():
            raise FileNotFoundError("Upload session not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if offset < 0 or offset + content_length > int(meta["total_bytes"]) + 1024 * 1024:
            raise ValueError("Chunk offset out of range.")

        rem = int(content_length)
        written = 0
        mode = "r+b" if part_path.exists() else "wb"
        with part_path.open(mode) as fh:
            fh.seek(offset)
            while rem > 0:
                chunk = stream.read(min(262144, rem))
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                rem -= len(chunk)
        meta["received_bytes"] = max(int(meta.get("received_bytes", 0)), int(offset + written))
        meta["updated_ts"] = time.time()
        _atomic_write_json(meta_path, meta)
        return meta

    def abort_upload(self, upload_id: str) -> None:
        if is_safe_id(upload_id):
            shutil.rmtree(self.uploads_dir / upload_id, ignore_errors=True)

    def complete_upload(self, upload_id: str) -> dict[str, Any]:
        if not is_safe_id(upload_id):
            raise ValueError("Invalid upload ID.")
        up_dir = self.uploads_dir / upload_id
        meta_path = up_dir / "meta.json"
        part_path = up_dir / "upload.part"
        if not meta_path.is_file() or not part_path.is_file():
            raise FileNotFoundError("Upload session not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_size = int(part_path.stat().st_size)
        expected_size = int(meta["total_bytes"])
        if actual_size != expected_size:
            raise ValueError(f"Incomplete upload ({actual_size}/{expected_size} bytes).")

        job_id = f"q_{time.strftime('%Y%m%d_%H%M%S')}_{new_id()[:8]}"
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(meta["filename"]).suffix.lower() or ".mp4"
        video_path = job_dir / f"input{ext}"
        part_path.replace(video_path)
        shutil.rmtree(up_dir, ignore_errors=True)

        try:
            vmeta = probe_video_meta(video_path)
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise ValueError(f"Uploaded file is not a valid video: {exc}") from None

        now = time.time()
        ttl_hours = float(self.retention()["video_ttl_hours"])
        job = {
            "id": job_id,
            "filename": meta["filename"],
            "stem": Path(meta["filename"]).stem or job_id,
            "video_file": video_path.name,
            "video_deleted": False,
            "video_deleted_at": None,
            "video_deleted_reason": None,
            "video_ttl_hours": ttl_hours,
            "video_expires_at": now + ttl_hours * 3600.0,
            "video": vmeta,
            "status": "ready",
            "created_at": utc_now_iso(),
            "created_ts": now,
            "started_at": None,
            "finished_at": None,
            "elapsed_s": 0.0,
            "realtime_x": 0.0,
            "error": None,
            "progress": {"phase": "ready", "done": 0, "total": 0, "pct": 0.0, "msg": "Video ready to extract"},
            "summary": None,
            "ass_file": None,
            "srt_file": None,
            "log_tail": [],
        }
        self.save_job(job)
        return self.enrich_job(job)

    # ── Jobs ─────────────────────────────────────────────────────────────────
    def job_dir(self, job_id: str) -> Path:
        if not is_safe_id(job_id):
            raise ValueError("Invalid job ID.")
        return self.jobs_dir / job_id

    def load_job(self, job_id: str) -> dict[str, Any]:
        jdir = self.job_dir(job_id)
        jfile = jdir / "job.json"
        if not jfile.is_file():
            raise FileNotFoundError("Job not found.")
        return json.loads(jfile.read_text(encoding="utf-8"))

    def save_job(self, job: dict[str, Any]) -> None:
        with self._lock:
            jdir = self.job_dir(job["id"])
            _atomic_write_json(jdir / "job.json", job)

    def enrich_job(self, job: dict[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(job)
        jdir = self.jobs_dir / out["id"]
        prog_path = jdir / "progress.json"
        if out.get("status") == "running" and prog_path.is_file():
            try:
                out["progress"] = json.loads(prog_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        now = time.time()
        exp = float(out.get("video_expires_at") or 0.0)
        out["video_remaining_s"] = max(0, int(round(exp - now))) if not out.get("video_deleted") and exp else 0
        out["has_ass"] = bool(out.get("ass_file") and (jdir / out["ass_file"]).is_file())
        out["has_srt"] = bool(out.get("srt_file") and (jdir / out["srt_file"]).is_file())
        return out

    def list_jobs(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for jfile in self.jobs_dir.glob("*/job.json"):
            try:
                items.append(self.enrich_job(json.loads(jfile.read_text(encoding="utf-8"))))
            except Exception:
                continue
        items.sort(key=lambda j: float(j.get("created_ts") or 0.0), reverse=True)
        return items

    def delete_job_video(self, job_id: str, *, reason: str = "manual") -> dict[str, Any]:
        with self._lock:
            job = self.load_job(job_id)
            if job.get("status") in ("running", "queued"):
                raise RuntimeError("Cannot delete video while the job is running or queued.")
            jdir = self.job_dir(job_id)
            vfile = job.get("video_file")
            if vfile:
                (jdir / vfile).unlink(missing_ok=True)
            for jpg in jdir.glob("frame_cache_*.jpg"):
                jpg.unlink(missing_ok=True)
            job["video_deleted"] = True
            job["video_deleted_at"] = utc_now_iso()
            job["video_deleted_reason"] = reason
            job["video_expires_at"] = time.time()
            self.save_job(job)
            return self.enrich_job(job)

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            job = self.load_job(job_id)
            if job.get("status") == "running":
                raise RuntimeError("Cancel the running job first before deleting it.")
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def purge_expired_videos(self) -> dict[str, int]:
        """Automatically remove expired videos based on video_ttl_hours and orphaned uploads."""
        now = time.time()
        ret = self.retention()
        result_ttl_s = float(ret["result_ttl_days"]) * 86400.0
        upload_ttl_s = max(float(ret["video_ttl_hours"]), 6.0) * 3600.0
        deleted_videos = 0
        deleted_jobs = 0
        deleted_uploads = 0

        with self._lock:
            for meta_path in list(self.uploads_dir.glob("*/meta.json")):
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    ts = float(meta.get("updated_ts") or meta.get("created_ts") or 0.0)
                    if ts and (now - ts) > upload_ttl_s:
                        shutil.rmtree(meta_path.parent, ignore_errors=True)
                        deleted_uploads += 1
                except Exception:
                    continue

            for jfile in list(self.jobs_dir.glob("*/job.json")):
                try:
                    job = json.loads(jfile.read_text(encoding="utf-8"))
                except Exception:
                    continue
                status = job.get("status")
                if status in ("running", "queued"):
                    continue
                created_ts = float(job.get("created_ts") or 0.0)
                exp = float(job.get("video_expires_at") or 0.0)
                if not job.get("video_deleted") and exp and now >= exp:
                    try:
                        self.delete_job_video(job["id"], reason="ttl_expired")
                        deleted_videos += 1
                    except Exception:
                        pass
                if created_ts and (now - created_ts) > result_ttl_s and job.get("video_deleted"):
                    shutil.rmtree(jfile.parent, ignore_errors=True)
                    deleted_jobs += 1

        return {
            "deleted_videos": deleted_videos,
            "deleted_jobs": deleted_jobs,
            "deleted_uploads": deleted_uploads,
        }
