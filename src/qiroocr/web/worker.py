"""FIFO job queue, cancellation, and TTL cleanup scheduler for QiroOCR Web."""
from __future__ import annotations

import copy
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from qiroocr.config import _deep_merge
from qiroocr.models import Preset
from qiroocr.web.store import WebStore, utc_now_iso


class JobManager:
    """Manage subprocess extraction jobs and automatic TTL cleanup."""

    def __init__(
        self,
        store: WebStore,
        *,
        python_exe: str | None = None,
        runner_module: str = "qiroocr.web.job_runner",
        janitor_interval_s: float = 60.0,
    ) -> None:
        self.store = store
        self.python_exe = python_exe or sys.executable
        self.runner_module = runner_module
        self.janitor_interval_s = max(1.0, float(janitor_interval_s))
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._active_id: str | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._cancelled_ids: set[str] = set()
        self._worker_thread: threading.Thread | None = None
        self._janitor_thread: threading.Thread | None = None

    def start(self) -> None:
        self._recover_interrupted_jobs()
        self.store.purge_expired_videos()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(target=self._worker_loop, name="qiroocr-worker", daemon=True)
            self._worker_thread.start()
        if self._janitor_thread is None or not self._janitor_thread.is_alive():
            self._janitor_thread = threading.Thread(target=self._janitor_loop, name="qiroocr-janitor", daemon=True)
            self._janitor_thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            proc = self._active_proc
            if proc is not None and proc.poll() is None:
                proc.terminate()
        self._queue.put("")

    def status_summary(self) -> dict:
        with self._lock:
            return {
                "active_job_id": self._active_id,
                "queued_count": self._queue.qsize(),
            }

    def _recover_interrupted_jobs(self) -> None:
        for job in self.store.list_jobs():
            st = job.get("status")
            if st == "running":
                job["status"] = "failed"
                job["error"] = "Process interrupted by service restart."
                job["finished_at"] = utc_now_iso()
                ttl_h = float(job.get("video_ttl_hours") or self.store.retention()["video_ttl_hours"])
                job["video_expires_at"] = time.time() + ttl_h * 3600.0
                self.store.save_job(job)
            elif st == "queued":
                self._queue.put(job["id"])

    def enqueue(self, job_id: str, start_spec: dict | None = None) -> dict:
        with self._lock:
            job = self.store.load_job(job_id)
            if job.get("video_deleted"):
                raise RuntimeError("Video has already been deleted from disk; upload again to reprocess.")
            jdir = self.store.job_dir(job_id)
            vpath = jdir / str(job["video_file"])
            if not vpath.is_file():
                raise FileNotFoundError("Video file no longer exists on the server.")
            if job.get("status") in ("running", "queued"):
                raise RuntimeError("Job is already queued or running.")

            req = start_spec or {}
            base_cfg = self.store.load_config_raw()
            cfg_override = req.get("config") or {}
            merged_cfg = _deep_merge(base_cfg, cfg_override)
            # Preserve stored Gemini key unless the request explicitly sends a new one.
            old_key = str((base_cfg.get("gemini") or {}).get("api_key", "") or "").strip()
            inc_key = str(((cfg_override.get("gemini") or {}).get("api_key", "") or "")).strip()
            if inc_key and not inc_key.startswith("••••"):
                merged_cfg.setdefault("gemini", {})["api_key"] = inc_key
            else:
                merged_cfg.setdefault("gemini", {})["api_key"] = old_key

            preset_data = req.get("preset")
            if not isinstance(preset_data, dict):
                pid = req.get("preset_id") or merged_cfg.get("active_preset_id")
                plist = merged_cfg.get("presets") or []
                preset_data = next((p for p in plist if p.get("id") == pid), plist[0] if plist else Preset(name="Default").to_dict())

            ttl_hours = float(
                req.get("video_ttl_hours")
                or (merged_cfg.get("retention") or {}).get("video_ttl_hours")
                or self.store.retention()["video_ttl_hours"]
            )
            ttl_hours = round(min(72.0, max(0.05, ttl_hours)), 2)

            spec = {
                "job_id": job_id,
                "stem": Path(str(job.get("stem") or job_id)).name,
                "video_path": str(vpath),
                "config": merged_cfg,
                "preset": preset_data,
                "auto_scale": bool(req.get("auto_scale", True)),
            }
            (jdir / "job_spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
            (jdir / "progress.json").unlink(missing_ok=True)
            (jdir / "result_meta.json").unlink(missing_ok=True)

            job["status"] = "queued"
            job["error"] = None
            job["video_ttl_hours"] = ttl_hours
            job["video_expires_at"] = time.time() + max(ttl_hours, 2.0) * 3600.0
            job["progress"] = {"phase": "queued", "done": 0, "total": 1, "pct": 0.0, "msg": "Queued…"}
            job["config_snapshot"] = {
                "engine": merged_cfg.get("global", {}).get("engine"),
                "lang": merged_cfg.get("global", {}).get("lang"),
                "signs": bool(merged_cfg.get("signs", {}).get("enabled")),
                "validation": bool(merged_cfg.get("validation", {}).get("enabled")),
                "preset_name": preset_data.get("name"),
            }
            self.store.save_job(job)
            self._cancelled_ids.discard(job_id)
            self._queue.put(job_id)
            return self.store.enrich_job(job)

    def cancel(self, job_id: str) -> dict:
        with self._lock:
            job = self.store.load_job(job_id)
            self._cancelled_ids.add(job_id)
            if job_id == self._active_id and self._active_proc is not None and self._active_proc.poll() is None:
                self._active_proc.terminate()
            if job.get("status") == "queued":
                job["status"] = "cancelled"
                job["finished_at"] = utc_now_iso()
                ttl_h = float(job.get("video_ttl_hours") or self.store.retention()["video_ttl_hours"])
                job["video_expires_at"] = time.time() + ttl_h * 3600.0
                job["progress"] = {"phase": "cancelled", "done": 0, "total": 1, "pct": 0.0, "msg": "Canceled"}
                self.store.save_job(job)
            return self.store.enrich_job(job)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not job_id or self._stop.is_set():
                continue
            try:
                self._run_single(job_id)
            except Exception as exc:
                try:
                    job = self.store.load_job(job_id)
                    job["status"] = "failed"
                    job["error"] = f"Internal manager error: {exc}"
                    job["finished_at"] = utc_now_iso()
                    ttl_h = float(job.get("video_ttl_hours") or self.store.retention()["video_ttl_hours"])
                    job["video_expires_at"] = time.time() + ttl_h * 3600.0
                    self.store.save_job(job)
                except Exception:
                    pass

    def _run_single(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._cancelled_ids:
                return
            job = self.store.load_job(job_id)
            if job.get("status") != "queued":
                return
            jdir = self.store.job_dir(job_id)
            job["status"] = "running"
            job["started_at"] = utc_now_iso()
            job["progress"] = {"phase": "prep", "done": 0, "total": 1, "pct": 0.0, "msg": "Starting OCR process…"}
            self.store.save_job(job)
            self._active_id = job_id

        log_path = jdir / "run.log"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        src_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else src_root
        cmd = [self.python_exe, "-m", self.runner_module, "--job-dir", str(jdir)]

        t0 = time.monotonic()
        with log_path.open("w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
            with self._lock:
                self._active_proc = proc
            while proc.poll() is None:
                if self._stop.is_set() or job_id in self._cancelled_ids:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                time.sleep(0.35)
            rc = proc.wait()

        with self._lock:
            self._active_proc = None
            self._active_id = None

        shutil.rmtree(jdir / "out", ignore_errors=True)
        elapsed = round(time.monotonic() - t0, 2)
        log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = [ln for ln in log_lines[-40:] if ln.strip()][-15:]

        job = self.store.load_job(job_id)
        ttl_h = float(job.get("video_ttl_hours") or self.store.retention()["video_ttl_hours"])
        now = time.time()
        job["finished_at"] = utc_now_iso()
        job["elapsed_s"] = elapsed
        job["video_expires_at"] = now + ttl_h * 3600.0
        job["log_tail"] = log_tail

        res_meta_path = jdir / "result_meta.json"
        if job_id in self._cancelled_ids or rc == 130:
            job["status"] = "cancelled"
            job["progress"] = {"phase": "cancelled", "done": 0, "total": 1, "pct": 0.0, "msg": "Canceled by user"}
            if self.store.retention().get("delete_video_on_cancel"):
                self.store.save_job(job)
                self.store.delete_job_video(job_id, reason="cancelled")
                return
        elif rc == 0 and res_meta_path.is_file():
            rmeta = json.loads(res_meta_path.read_text(encoding="utf-8"))
            job["status"] = "completed"
            job["ass_file"] = rmeta.get("ass_file")
            job["srt_file"] = rmeta.get("srt_file")
            job["realtime_x"] = rmeta.get("realtime_x", 0.0)
            job["summary"] = {
                "total_lines": rmeta.get("total_lines", 0),
                "zones": rmeta.get("zones", []),
                "phase_times": rmeta.get("phase_times", {}),
                "lens_note": rmeta.get("lens_note", ""),
            }
            job["progress"] = {
                "phase": "done",
                "done": 1,
                "total": 1,
                "pct": 100.0,
                "msg": f"Completed ({rmeta.get('total_lines', 0)} lines in {elapsed:.1f}s)",
            }
        else:
            job["status"] = "failed"
            tail_err = "\n".join(log_tail[-8:]) or f"Process exited with code {rc}"
            job["error"] = tail_err[-1500:]
            job["progress"] = {"phase": "failed", "done": 0, "total": 1, "pct": 0.0, "msg": "Extraction error"}

        self.store.save_job(job)

    def _janitor_loop(self) -> None:
        while not self._stop.wait(self.janitor_interval_s):
            try:
                self.store.purge_expired_videos()
            except Exception:
                pass
