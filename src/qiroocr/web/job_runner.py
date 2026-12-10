"""Isolated subprocess OCR job runner for QiroOCR Web."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

from qiroocr.config import AppConfig
from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.extraction.runner import run_extraction, write_outputs
from qiroocr.models import Preset
from qiroocr.web.store import _atomic_write_json, parse_ass_preview

_CANCELLED = False


def _on_sigterm(_signum, _frame) -> None:
    global _CANCELLED
    _CANCELLED = True


def _resolve_preset(spec: dict[str, Any], vw: int, vh: int) -> Preset:
    raw_preset = spec.get("preset")
    if isinstance(raw_preset, dict):
        preset = Preset.from_dict(raw_preset)
    else:
        preset = Preset(name="Auto")
    auto_scale = bool(spec.get("auto_scale", True))
    if auto_scale and preset.video_width and preset.video_height and (preset.video_width != vw or preset.video_height != vh):
        preset = preset.scaled_to(vw, vh)
    return preset


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _on_sigterm)
    ap = argparse.ArgumentParser(description="Run a QiroOCR Web job")
    ap.add_argument("--job-dir", required=True)
    args = ap.parse_args(argv)

    jdir = Path(args.job_dir)
    spec = json.loads((jdir / "job_spec.json").read_text(encoding="utf-8"))
    video_path = Path(spec["video_path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cfg_dict = spec["config"]
    presets = [Preset.from_dict(spec["preset"])] if isinstance(spec.get("preset"), dict) else []
    cfg = AppConfig(cfg_dict, presets, path=jdir / "used_config.json")
    cfg.output["save_in_video_dir"] = False
    cfg.output["output_dir"] = str(jdir / "out")
    cfg.output["autosave_session"] = False
    Path(cfg.output["output_dir"]).mkdir(parents=True, exist_ok=True)

    if str(cfg.globals.get("device") or "").lower() == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    from qiroocr.extraction.pipeline import probe

    info = probe(str(video_path))
    preset = _resolve_preset(spec, int(info.width), int(info.height))
    if bool(cfg.signs.get("enabled")) and not preset.enabled_zones():
        preset = Preset(name="Signs", video_width=info.width, video_height=info.height)
    elif not preset.enabled_zones():
        raise RuntimeError("No active valid zone to extract subtitles.")

    progress_path = jdir / "progress.json"
    t0 = time.monotonic()
    last_flush = [0.0]

    def on_progress(phase: str, done: int, total: int, msg: str) -> None:
        now = time.monotonic()
        if done < total and (now - last_flush[0]) < 0.35:
            return
        last_flush[0] = now
        pct = round((done / total * 100.0), 1) if total else 0.0
        _atomic_write_json(progress_path, {
            "phase": str(phase or "ocr"),
            "done": int(done),
            "total": int(total),
            "pct": pct,
            "msg": str(msg or ""),
            "elapsed_s": round(now - t0, 1),
        })

    on_progress("prep", 0, 1, "Starting extraction…")
    try:
        result = run_extraction(
            str(video_path),
            preset,
            cfg,
            progress=on_progress,
            is_cancelled=lambda: _CANCELLED,
        )
        from qiroocr.extraction.sign_scanner import ensure_signs_for_result

        ensure_signs_for_result(
            str(video_path),
            result,
            preset,
            cfg,
            progress=on_progress,
            is_cancelled=lambda: _CANCELLED,
        )
    except ExtractionCancelled:
        _atomic_write_json(jdir / "result_meta.json", {"status": "cancelled", "elapsed_s": round(time.monotonic() - t0, 2)})
        return 130

    written = write_outputs(result, preset, cfg, str(video_path))
    elapsed = round(time.monotonic() - t0, 2)
    dur_s = float(info.seconds() or 0.0)
    realtime_x = round(dur_s / elapsed, 2) if elapsed > 0 and dur_s > 0 else 0.0

    ass_out: Path | None = None
    srt_out: Path | None = None
    stem = str(spec.get("stem") or video_path.stem)
    for p in written:
        src = Path(p)
        if src.suffix.lower() == ".ass":
            ass_out = jdir / f"{stem}.ass"
            ass_out.write_bytes(src.read_bytes())
        elif src.suffix.lower() == ".srt":
            srt_out = jdir / f"{stem}.srt"
            srt_out.write_bytes(src.read_bytes())

    zones_summary = [
        {
            "zone_name": r.zone_name,
            "subs": int(r.subs),
            "low_conf": int(r.low_conf),
            "lens_fixed": int(r.lens_fixed),
        }
        for r in (getattr(result, "reports", None) or [])
    ]
    phase_times = {
        k: round(v, 3) if isinstance(v, float) else v
        for k, v in (getattr(result, "phase_times", None) or {}).items()
    }
    preview = parse_ass_preview(ass_out) if ass_out else []
    _atomic_write_json(jdir / "subtitles.json", {"lines": preview})
    _atomic_write_json(jdir / "result_meta.json", {
        "status": "completed",
        "elapsed_s": elapsed,
        "realtime_x": realtime_x,
        "total_lines": int(result.total()),
        "ass_file": ass_out.name if ass_out else None,
        "srt_file": srt_out.name if srt_out else None,
        "zones": zones_summary,
        "phase_times": phase_times,
        "lens_note": getattr(result, "lens_note", "") or "",
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
