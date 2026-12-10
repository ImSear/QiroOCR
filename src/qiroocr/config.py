"""Persistent configuration in ``config.json`` beside the app.

Missing settings retain their defaults, allowing older or incomplete files to load.
The v1 schema (one ``saved_crop_box``) is migrated to v2 presets with multiple zones.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from qiroocr.models import Preset, StyleSpec, Zone, new_id

# App root: src/qiroocr/config.py -> src/qiroocr -> src -> root
APP_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = APP_ROOT / "config.json"
BACKUP_V1_PATH = APP_ROOT / "config.v1.bak.json"

DEFAULTS: dict = {
    "validation": {
        "enabled": True,
        "url": "http://127.0.0.1:8000",
        "backend": "qirojudge",
        "custom": {},
        "reject_flash": True,
        "flash_max_frames": 2,
        "flash_has_text": 0.35,
        "model": "0.8b",
        "quantization": "Q8_0",
        "timeout_s": 90,
        "auto_correct": True,
        "reject_empty": True,
        "reject_scene_noise": True,
        "language_check": True,
        "quarantine_noise": True,
        "expected_languages": "zh_en",
        "language_threshold": 0.9,
        "on_failure": "pause",
        "auto_start": True,
        "confirm_threshold": 0.98,
        "presence_threshold": 0.5,
        "cache_dir": ".cache/qirojudge",
        # Sample line boundaries and skip clean cuts with confidence >= 0.98
        # to reduce validation calls.
        "simple_samples": 2,
        "skip_confident": True,
        "selective": False,
        "selective_mode": "balanced",
        "selective_conf": 0.97,
        "selective_flash_conf": 0.90,
        "selective_min_frames": 8,
        "selective_min_chars": 3,
        "parallel": "auto",
        "speed_jpeg": True,
        # Without CUDA, auto compares Vulkan and CPU performance once.
        "device": "auto",
    },
    "signs": {
        "enabled": False,
        "time_mode": "global",   # "global" (follow global time range) | "custom" (custom sign range)
        "time_start": "",        # "HH:MM:SS" or "HH:MM:SS.zzz" when time_mode == "custom" ("" = 00:00:00)
        "time_end": "",          # "HH:MM:SS" or "HH:MM:SS.zzz" when time_mode == "custom" ("" = end of video)
        "fast_scan": True,
        "use_neural_gate": True,
        "scan_every_frames": 1,
        "scan_interval_s": 0.45,
        "min_confidence": 0.75,
        "track_gap_frames": 2,
        "min_duration_s": 0.28,
        "chinese_only": True,
        "filter_watermarks": True,
        "native_roi_reocr": True,
        "det_limit_side": 800,
    },
    "version": 2,
    "active_preset_id": None,
    "presets": [],
    "global": {
        # Parameters passed to OCR / timeline extraction.
        "frames_to_skip": 0,
        "conf_threshold": 75,
        "sim_threshold": 65,
        "lang": "ch",
        # OCR engine: "paddle" (PaddleOCR + visual validation) or "fast" (QiroJudge + Google Lens).
        "engine": "paddle",
        "fast_split_changes": True,    # Fast engine: split text changes within a line (higher quality and cost).
        "fast_lens_workers": 8,
        "fast_lens_mode": "selective", # "selective" (uncertain only), "all", or "offline" (100% local)
        "time_start": "00:00:00",
        "time_end": "",
        "similar_image_threshold": 100,
        "similar_pixel_threshold": 25,
        "brightness_threshold": None,
        "use_gpu": True,
        "device": "gpu",
        "perf_profile": "auto",
        "batch_size": 16,
        "ocr_chunks": "auto",
        "speed_prefetch8": True,
        "speed_reuse_kernels": True,
        # PaddleOCR models: auto, server, or mobile.
        "ocr_models": "auto",
        # Fast-mode backend: auto, onnx, or paddle.
        # ONNX device: auto benchmarks DirectML against CPU; dml and cpu force a device.
        "ocr_backend": "auto",
        "ocr_onnx_device": "auto",
        # Similarity threshold for merging nearly identical lines.
        "merge_similarity": 0.80,
        "normalize_script": "none",
    },
    "output": {
        "save_in_video_dir": True,
        "output_dir": "",
        "write_ass": True,
        "write_srt": True,
        # ASS signs: simple uses one line with {\an1}/{\an2}, adding {\pos} for overlaps
        # and a description after \N{\fsN}; exact uses measured position, rotation, and size.
        "sign_format": "simple",
        "sign_desc_fs": 40,
        # Session autosave
        # Persist long-running sessions periodically and at the end of each phase
        # so closing the window does not lose progress.
        "autosave_session": True,
        "autosave_interval_s": 20,
        "keep_sessions": 10,
        # Also write partial ASS/SRT files at each checkpoint. Disabled by default
        # because incomplete files can be misleading.
        "autosave_files": False,
    },
    "lens": {
        "enabled": False,
        "cache_enabled": True,
        # Reread lines below this confidence percentage with Google Lens.
        "trigger_below_conf": 85,
        "max_calls": 200,
        "delay_ms": 300,
        "workers": 4,
        "ocr_language": "zh",
        "tight_crop": True,
        "crop_padding": 12,
        "min_height": 64,
        "timeout_s": 60,
        "venv_python": r"venv-lens-new\Scripts\python.exe",
        # Retries
        # Lens is an unofficial remote service, so transient network failures or limits
        # can interrupt individual calls. Retry by restarting the worker; failed items
        # remain marked for retry from the table without repeating OCR.
        "retries": 2,
        "retry_delay_ms": 1500,
        # Stop after this many consecutive failures with retries exhausted; repeatedly
        # calling an unavailable service wastes time.
        "abort_after_failures": 3,
    },
    "cleanup": {
        # Check lines outside the expected script with Lens. Disabled by default
        # because it consumes Google calls.
        "enabled": False,
        "expected_language": "auto",   # auto uses global.lang
        # Fraction of foreign letters above which a line is suspicious.
        "foreign_ratio": 0.34,
        "verify_with_lens": True,
        "max_calls": 200,
    },
    "gemini": {
        # Optional Gemini review corrects text and adds signs without changing existing
        # timings. New signs are timed from video; crops and frames are sent to Google.
        "enabled": False,
        "api_key": "",
        "model": "gemini-3.8-flash",
        "fix_text": True,
        "add_signs": True,
        "mode": "safe",          # safe preserves validated lines unless another reading agrees · apply_all
        "min_similarity": 0.5,
        "batch": 12,
        "sign_interval_s": 2.0,
        "sign_batch": 6,
        "sign_max_s": 20.0,
        "sign_threshold": 10.0,
        # Video mode uploads the configured segment in the background at video_fps.
        # Gemini sign timings are used only if OCR cannot read the sign;
        # video_save_ass also saves <video>.gemini.ass for comparison.
        "source": "video",       # video or individual frames at sign_interval_s
        "video_fps": 3.0,
        "video_max_side": 1280,
        "video_segment_s": 300.0,
        "video_resolution": "",  # Optional mediaResolution (e.g. MEDIA_RESOLUTION_LOW).
        "video_save_ass": False,
        "video_workers": 3,      # Concurrent background video segments.
        "text_workers": 3,       # Concurrent text correction batches.
        # Search extraction segments, the entire video (all), or custom sign_ranges
        # such as "00:00-02:30, 31:40-".
        "sign_range": "extraction",
        "sign_ranges": "",
        "chinese_only": True,    # Only signs with Chinese text, excluding logos and other languages.
        "sign_frames_to_skip": 1,
    },
    "grouping": {
        # Group bursts where OCR splits one line into several short events.
        "enabled": True,
        "max_gap_s": 0.30,     # Maximum gap between burst members.
        "stable_dialogues": True,
        "stable_gap_s": 0.50,
        "stable_span_s": 15.0,
        "max_burst_s": 1.50,   # Maximum duration of the entire burst.
        "short_len": 4,        # Text at or above this length is not considered short.
        "auto_apply": True,    # Apply clear cases without prompting.
        "suggest": True,       # Offer uncertain cases in the suggestions dialog.
        # Mark rolling credits and letter-by-letter fade residue as discarded;
        # they can be recovered later.
        "drop_credits": True,
        "drop_residue": True,
        "protect_repeated_dialogues": True,
        "zone_style_filter": True,
    },
    "playback": {"hwaccel": "auto"},  # auto: hardware with fallback; off: CPU
    "overlay": {
        "visible": False,          # Draw subtitles over the frame.
        "ghosts": True,            # Show related burst events in gray.
        "apply_to_all_zones": True,   # Apply moves and resizes to all styles.
    },
    "ui": {
        "window": None,      # [x, y, w, h]
        "splitter": None,    # [left, right]
        "language": "en",
    },
}


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursively merge dictionaries, keeping defaults for missing keys."""
    out = copy.deepcopy(base)
    for key, value in (over if over else {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class AppConfig:
    """Application settings in ``data`` and presets as objects."""

    def __init__(self, data: dict | None = None, presets: list[Preset] | None = None,
                 path: Path | None = None) -> None:
        self.data = _deep_merge(DEFAULTS, data or {})
        self.presets: list[Preset] = presets if presets is not None else []
        self.data.pop("presets", None)  # Presets live in self.presets.
        # Save back to the source path by default, keeping test configurations
        # separate from the user configuration.
        self.path = Path(path) if path else CONFIG_PATH

    # ── Settings blocks ──────────────────────────────────────────────────────
    @property
    def globals(self) -> dict:
        return self.data["global"]

    @property
    def output(self) -> dict:
        return self.data["output"]

    @property
    def lens(self) -> dict:
        return self.data["lens"]

    @property
    def cleanup(self) -> dict:
        return self.data["cleanup"]

    @property
    def validation(self) -> dict:
        return self.data["validation"]

    @property
    def signs(self) -> dict:
        return self.data["signs"]

    @property
    def gemini(self) -> dict:
        return self.data["gemini"]

    @property
    def grouping(self) -> dict:
        return self.data["grouping"]

    @property
    def playback(self) -> dict:
        return self.data["playback"]

    @property
    def overlay(self) -> dict:
        return self.data["overlay"]

    @property
    def ui(self) -> dict:
        return self.data["ui"]

    def lens_python(self) -> Path:
        """Return the absolute path to the isolated Lens interpreter."""
        raw = self.lens.get("venv_python") or DEFAULTS["lens"]["venv_python"]
        if str(raw).replace("\\", "/") == "venv-lens/Scripts/python.exe" and (APP_ROOT / "venv-lens-new/Scripts/python.exe").exists():
            raw = "venv-lens-new/Scripts/python.exe"
        p = Path(raw)
        return p if p.is_absolute() else (APP_ROOT / p)

    # ── Presets ──────────────────────────────────────────────────────────────
    def active_preset(self) -> Preset | None:
        pid = self.data.get("active_preset_id")
        found = next((p for p in self.presets if p.id == pid), None)
        if found is None and self.presets:
            found = self.presets[0]
            self.data["active_preset_id"] = found.id
        return found

    def set_active_preset(self, preset_id: str) -> None:
        if any(p.id == preset_id for p in self.presets):
            self.data["active_preset_id"] = preset_id

    def preset_by_id(self, preset_id: str) -> Preset | None:
        return next((p for p in self.presets if p.id == preset_id), None)

    def unique_preset_name(self, base: str) -> str:
        existing = {p.name for p in self.presets}
        if base not in existing:
            return base
        i = 2
        while f"{base} {i}" in existing:
            i += 1
        return f"{base} {i}"

    def add_preset(self, name: str, video_w: int = 0, video_h: int = 0) -> Preset:
        preset = Preset(
            id=new_id(),
            name=self.unique_preset_name(name or "New preset"),
            video_width=video_w,
            video_height=video_h,
            zones=[],
        )
        self.presets.append(preset)
        self.data["active_preset_id"] = preset.id
        return preset

    def duplicate_preset(self, preset_id: str) -> Preset | None:
        src = self.preset_by_id(preset_id)
        if src is None:
            return None
        clone = src.copy_with_new_id(self.unique_preset_name(f"{src.name} (copy)"))
        self.presets.append(clone)
        self.data["active_preset_id"] = clone.id
        return clone

    def delete_preset(self, preset_id: str) -> None:
        self.presets = [p for p in self.presets if p.id != preset_id]
        if self.data.get("active_preset_id") == preset_id:
            self.data["active_preset_id"] = self.presets[0].id if self.presets else None

    # ── Persistence ──────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        out = copy.deepcopy(self.data)
        out["version"] = 2
        out["presets"] = [p.to_dict() for p in self.presets]
        return out

    def save(self, path: Path | None = None) -> None:
        target = Path(path) if path else self.path
        try:
            # Atomic replacement avoids leaving a partially written config.
            tmp = target.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
            tmp.replace(target)
        except OSError as exc:
            print(f"Could not save settings: {exc}")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        target = Path(path) if path else CONFIG_PATH
        raw: dict = {}
        try:
            with target.open(encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            pass
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read config.json ({exc}); using default values.")
            raw = {}

        migrated = bool(raw) and int(raw.get("version", 1)) < 2
        if migrated:
            raw = migrate_v1(raw, target)

        presets = [Preset.from_dict(p) for p in (raw.get("presets") or [])]
        cfg = cls(raw, presets, path=target)
        if cfg.presets and not cfg.data.get("active_preset_id"):
            cfg.data["active_preset_id"] = cfg.presets[0].id
        if migrated:
            # Save the migrated config so subsequent launches do not migrate again.
            # The original is backed up to config.v1.bak.json when possible.
            cfg.save(target)
        return cfg


def migrate_v1(old: dict, source_path: Path) -> dict:
    """Convert the legacy v1 flat schema to v2 presets.

    ``saved_crop_box`` becomes a single-zone preset; thresholds and output
    options move to the ``global`` and ``output`` blocks, respectively.
    """
    try:
        if source_path.exists() and not BACKUP_V1_PATH.exists():
            shutil.copy2(source_path, BACKUP_V1_PATH)
    except OSError:
        pass

    new = copy.deepcopy(DEFAULTS)
    g = new["global"]
    for key in ("frames_to_skip", "conf_threshold", "sim_threshold"):
        if key in old:
            g[key] = old[key]

    out = new["output"]
    if "save_srt_in_vid_dir" in old:
        out["save_in_video_dir"] = bool(old["save_srt_in_vid_dir"])
    if "output_dir" in old:
        out["output_dir"] = old["output_dir"] or ""

    box = old.get("saved_crop_box")
    if box and len(box) == 4:
        zone = Zone(
            id=new_id(),
            name="Dialogue",
            x=int(box[0]), y=int(box[1]), w=int(box[2]), h=int(box[3]),
            style=StyleSpec(name="Dialogo", alignment=2),
        )
        preset = Preset(id=new_id(), name="Imported", zones=[zone])
        new["presets"] = [preset.to_dict()]
        new["active_preset_id"] = preset.id

    return new
