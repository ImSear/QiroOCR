"""Headless entry point: ``python -m qiroocr --cli --video X``.

Provides CLI access to subtitle extraction, sign detection, and benchmarks without launching the GUI.
"""
from __future__ import annotations

import argparse
import sys

from qiroocr.config import AppConfig
from qiroocr.extraction.pipeline import ExtractionCancelled
from qiroocr.extraction.runner import run_extraction, write_outputs
from qiroocr.i18n import tr, trf
from qiroocr.models import Preset, StyleSpec, Zone


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qiroocr --cli", description=tr("Subtitle extractor"))
    p.add_argument("--video", required=True, help=tr("Video path"))
    p.add_argument("--preset", help=tr("Preset name (defaults to the active preset)"))
    p.add_argument("--zone", action="append", metavar="X,Y,W,H",
                   help=tr("Explicit zone; ignores the preset. Repeatable."))
    p.add_argument("--auto-zone", action="store_true",
                   help=tr("Automatically detect dialogue subtitle zone(s) before extraction"))
    p.add_argument("--start", help=tr("Global start HH:MM:SS"))
    p.add_argument("--end", help=tr("Global end HH:MM:SS"))
    p.add_argument("--full-video", action="store_true", help=tr("Ignore global and zone time limits"))
    p.add_argument("--out", help=tr("Output folder (defaults to the video folder)"))
    p.add_argument("--onejev-cache-dir", help=tr("OneJev cache folder"))
    p.add_argument("--speed-skip-repeated", action="store_true", help=tr("Experiment with skipping repeated readings"))
    p.add_argument("--speed-selective-flash", action="store_true", help=tr("Selectively validate possible flashes"))
    p.add_argument("--speed-selective", action="store_true", help=tr("Validate selectively with OneJev"))
    p.add_argument("--speed-reuse-ocr", action="store_true", help=tr("Experiment with exact OCR reuse"))
    p.add_argument("--speed-jpeg", action="store_true", help=tr("Experiment with JPEG q95 for OneJev"))
    p.add_argument("--speed-prefetch8", action="store_true", help=tr("Experiment with prefetching eight frames"))
    p.add_argument("--speed-kernels", action="store_true", help=tr("Experiment with reused morphological kernels"))
    p.add_argument("--benchmark-session-path", help=tr("Save benchmark session to this path"))
    p.add_argument("--speed-async-session", action="store_true", help=tr("Experiment with asynchronous session saving"))
    p.add_argument("--srt-only", action="store_true", help=tr("Do not write the .ass"))
    p.add_argument("--lens", action="store_true", help=tr("Force review with Google Lens"))
    p.add_argument("--no-lens", action="store_true", help=tr("Disable Lens review"))
    p.add_argument("--device", choices=["auto","gpu","cpu"])
    p.add_argument("--quant", choices=["Q8_0","Q6_K"])
    p.add_argument("--onejev", choices=["0.8b","4b"], help=tr("OneJev model (defaults to 0.8b)"))
    p.add_argument("--decider", choices=["qirojudge","onejev-0.8b","onejev-4b","gemini"],
                   help=tr("Decision model (replaces --onejev)"))
    p.add_argument("--gemini",action="store_true",help=tr("Final review with Gemini (key in GEMINI_API_KEY or Settings)"))
    p.add_argument("--no-gemini", action="store_true", help=tr("Disable Gemini"))
    p.add_argument("--gemini-model",help=tr("Gemini model (defaults to the one in Settings)"))
    p.add_argument("--gemini-fps",type=float,help=tr("Video mode: frames per second to upload (e.g. 3)"))
    p.add_argument("--gemini-frames",action="store_true",help=tr("Gemini with single frames instead of video"))
    p.add_argument("--gemini-ass",action="store_true",help=tr("Also save <video>.gemini.ass with Gemini's timing"))
    p.add_argument("--gemini-signs",help=tr('Where to look for signs: extraction, all or ranges ("00:00-02:30, 31:40-")'))
    p.add_argument("--no-validation",action="store_true")
    p.add_argument("--signs", action="store_true", help=tr("Enable fast local sign detection"))
    p.add_argument("--signs-only", action="store_true", help=tr("Detect local signs only"))
    p.add_argument("--sign-interval", type=float, default=0.0, help=tr("Sampling interval for local signs (s)"))
    p.add_argument("--sign-time-mode", choices=["global", "custom"], help=tr("Time range mode for signs: global or custom"))
    p.add_argument("--sign-start", help=tr("Signs start HH:MM:SS"))
    p.add_argument("--sign-end", help=tr("Signs end HH:MM:SS"))
    p.add_argument("--no-signs",action="store_true")
    p.add_argument("--engine", choices=["paddle", "completo", "fast"],
                   help=tr("Engine: paddle / full engine or fast (QiroJudge + Lens)"))
    p.add_argument("--profile", choices=["auto", "max", "balanced", "laptop"], help=tr("Performance profile"))
    p.add_argument("--ocr-backend", choices=["auto", "onnx", "paddle"], help=tr("OCR backend"))
    p.add_argument("--ocr-models", choices=["auto", "mobile", "server"], help=tr("OCR models"))
    p.add_argument("--ocr-onnx-device", choices=["auto", "dml", "cpu"], help=tr("ONNX device"))
    p.add_argument("--normalize-script", choices=["none", "simplified"], help=tr("Normalize script on export"))
    p.add_argument("--lens-workers", type=int, default=0, help=tr("Concurrent Google Lens workers"))
    p.add_argument("--chunks", default="", help=tr("Parallel OCR extraction chunks (1, 2, 4 or auto)"))
    p.add_argument("--batch-size", type=int, default=0, help=tr("Full engine frame batch size (e.g. 16)"))
    p.add_argument("--onejev-parallel", default="", help=tr("Parallel slots for OneJev (1, 4, 8 or auto)"))
    p.add_argument("--onejev-url", default="", help=tr("URL of an already running OneJev server (e.g. shared on Colab)"))
    return p


def _zones_from_args(values: list[str]) -> list[Zone]:
    zones: list[Zone] = []
    for i, raw in enumerate(values, start=1):
        try:
            x, y, w, h = (int(v.strip()) for v in raw.split(","))
        except ValueError:
            raise SystemExit(trf("Malformed --zone: {} (expected X,Y,W,H)", repr(raw)))
        zones.append(Zone(name=f"Zone {i}", x=x, y=y, w=w, h=h,
                          style=StyleSpec(name=f"Zone{i}")))
    return zones


def run_cli(argv: list[str]) -> int:
    args = _build_parser().parse_args(argv)
    cfg = AppConfig.load()

    if args.speed_skip_repeated:
        cfg.validation["speed_skip_repeated"] = True
    if args.speed_selective:
        cfg.validation["selective"] = True
        cfg.validation["selective_mode"] = "balanced"
    if args.speed_selective_flash:
        cfg.validation["selective"] = True
        cfg.validation["selective_mode"] = "flash"
    if args.speed_reuse_ocr:
        cfg.globals["speed_reuse_ocr"] = True
    if args.speed_jpeg:
        cfg.validation["speed_jpeg"] = True
    if args.speed_prefetch8:
        cfg.globals["speed_prefetch8"] = True
    if args.speed_kernels:
        cfg.globals["speed_reuse_kernels"] = True
    if args.speed_async_session:
        cfg.output["speed_async_session"] = True
    if args.profile:
        from qiroocr.extraction.hardware import resolve_perf_profile
        cfg.globals["perf_profile"] = args.profile
        rec = resolve_perf_profile(cfg.globals)
        if not args.batch_size:
            cfg.globals["batch_size"] = rec["batch_size"]
        if not args.chunks:
            cfg.globals["ocr_chunks"] = rec["ocr_chunks"]
        if not args.onejev_parallel:
            cfg.validation["parallel"] = rec["onejev_parallel"]
        if not args.lens_workers:
            cfg.lens["workers"] = rec["lens_workers"]
    if args.ocr_backend:
        cfg.globals["ocr_backend"] = args.ocr_backend
    if args.ocr_models:
        cfg.globals["ocr_models"] = args.ocr_models
    if args.ocr_onnx_device:
        cfg.globals["ocr_onnx_device"] = args.ocr_onnx_device
    if args.normalize_script:
        cfg.globals["normalize_script"] = args.normalize_script
    if args.lens_workers and args.lens_workers > 0:
        cfg.lens["workers"] = int(args.lens_workers)
    if args.chunks:
        raw_ch = str(args.chunks).strip().lower()
        cfg.globals["ocr_chunks"] = "auto" if raw_ch == "auto" else max(1, int(raw_ch))
    if args.batch_size and args.batch_size > 0:
        cfg.globals["batch_size"] = int(args.batch_size)
    if args.onejev_parallel:
        raw_op = str(args.onejev_parallel).strip().lower()
        cfg.validation["parallel"] = "auto" if raw_op == "auto" else max(1, int(raw_op))
    if args.onejev_url:
        cfg.validation["url"] = str(args.onejev_url).strip()

    if args.onejev_cache_dir:
        cfg.validation["cache_dir"] = args.onejev_cache_dir
    import os
    profile = None
    if os.environ.get("QIRO_PROFILE") == "1":
        import atexit
        import re
        from qiroocr.profile import Profile
        label = os.environ.get("QIRO_PROFILE_LABEL", "run")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError("Invalid QIRO_PROFILE_LABEL")
        profile = Profile()
        profile.install()
        state = {"status": "incomplete"}
        atexit.register(lambda: profile.save(label, state["status"]))
        from qiroocr.validation.runtime import _shutdown_shared
        atexit.register(_shutdown_shared)

    if args.zone:
        preset = Preset(name="CLI", zones=_zones_from_args(args.zone))
    elif args.auto_zone and not args.signs_only:
        from qiroocr.extraction.auto_zone import detect_dialogue_zones

        zones = detect_dialogue_zones(args.video, device=args.device or "auto")
        if not zones and not args.signs:
            print(tr("No dialogue subtitle band was auto-detected."), file=sys.stderr)
            return 2
        preset = Preset(name="Auto", zones=zones)
    elif args.signs_only:
        preset = Preset(name="Signs")
    elif args.preset:
        preset = next((p for p in cfg.presets if p.name == args.preset), None)
        if preset is None:
            print(
                trf(
                    'Preset "{}" does not exist. Available: {}',
                    args.preset,
                    ", ".join(p.name for p in cfg.presets) or tr("(none)"),
                ),
                file=sys.stderr,
            )
            return 2
    else:
        preset = cfg.active_preset()
        if preset is None:
            print(tr("No presets configured; use --zone X,Y,W,H."), file=sys.stderr)
            return 2

    if args.engine:
        cfg.globals["engine"] = "paddle" if args.engine == "completo" else args.engine
    if args.full_video:
        cfg.globals["time_start"], cfg.globals["time_end"] = "00:00:00", ""
        for zone in preset.zones:
            zone.time_start, zone.time_end = "", ""
        cfg.signs["time_mode"] = "global"
        cfg.signs["time_start"] = ""
        cfg.signs["time_end"] = ""
    if args.no_gemini:
        cfg.data.setdefault("gemini", {})["enabled"] = False
    if args.device: cfg.globals["device"]=args.device
    if args.quant: cfg.validation["quantization"]=args.quant
    if args.onejev: cfg.validation["model"]=args.onejev
    if args.decider == "gemini":
        cfg.validation["backend"]="gemini"      # Gemini Decision (Google API): crops are sent to Google.
    elif args.decider == "qirojudge":
        cfg.validation["backend"]="qirojudge"
    elif args.decider:
        backend,_,size=args.decider.partition("-")
        cfg.validation["backend"],cfg.validation["model"]=backend,size
        if size=="0.8b": cfg.validation["quantization"]=args.quant or "Q8_0"
    if args.gemini:
        import os
        g=cfg.data.setdefault("gemini",{})
        g["enabled"]=True
        g["api_key"]=os.environ.get("GEMINI_API_KEY") or g.get("api_key","")
        if os.environ.get("GEMINI_ENDPOINT"): g["endpoint"]=os.environ["GEMINI_ENDPOINT"]
        if args.gemini_model: g["model"]=args.gemini_model
        if args.gemini_fps: g["source"],g["video_fps"]="video",args.gemini_fps
        if args.gemini_frames: g["source"]="frames"
        if args.gemini_ass: g["video_save_ass"]=True
        if args.gemini_signs:
            if args.gemini_signs in ("all","extraction"): g["sign_range"]=args.gemini_signs
            else: g["sign_range"],g["sign_ranges"]="custom",args.gemini_signs
    if args.no_validation: cfg.validation["enabled"]=False
    if args.signs: cfg.signs["enabled"] = True
    if args.signs_only:
        cfg.signs["enabled"] = True
        preset = Preset(name="Signs")
    if args.sign_interval and args.sign_interval > 0:
        cfg.signs["scan_interval_s"] = float(args.sign_interval)
        cfg.signs["fast_scan"] = True
    if args.sign_time_mode:
        cfg.signs["time_mode"] = args.sign_time_mode
    if args.sign_start is not None:
        cfg.signs["time_start"] = args.sign_start
    if args.sign_end is not None:
        cfg.signs["time_end"] = args.sign_end
    if (args.sign_start or args.sign_end) and not args.sign_time_mode:
        cfg.signs["time_mode"] = "custom"
    if args.no_signs: cfg.signs["enabled"]=False
    if args.start:
        cfg.globals["time_start"] = args.start
    if args.end:
        cfg.globals["time_end"] = args.end
    if args.out:
        cfg.output["save_in_video_dir"] = False
        cfg.output["output_dir"] = args.out
    if args.srt_only:
        cfg.output["write_ass"] = False
    if args.lens:
        cfg.lens["enabled"] = True
    if args.no_lens:
        cfg.lens["enabled"] = False

    last_line = [""]

    def progress(phase: str, done: int, total: int, msg: str) -> None:
        pct = (done / total * 100) if total else 0
        line = f"\r[{phase}] {done}/{total} ({pct:5.1f}%) {msg}"
        if line != last_line[0]:
            sys.stdout.write(line.ljust(78))
            sys.stdout.flush()
            last_line[0] = line

    print(f"Video : {args.video}")
    print(trf("Preset: {} — {} active zone(s)", preset.name, len(preset.enabled_zones())))
    saver = None
    if args.benchmark_session_path:
        from pathlib import Path
        from qiroocr.session import Session, SessionSaver
        saver = SessionSaver(args.video, preset, cfg, Session(path=Path(args.benchmark_session_path)))
    try:
        result = run_extraction(args.video, preset, cfg, progress, **({"saver": saver} if saver else {}))
        from qiroocr.extraction.sign_scanner import ensure_signs_for_result
        ensure_signs_for_result(args.video, result, preset, cfg, progress=progress)
    except ExtractionCancelled:
        if saver: saver.flush()
        print("\n" + tr("Canceled."))
        return 130
    except Exception as exc:
        if saver: saver.flush()
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    print()
    for report in result.reports:
        print(trf(
            "  {} {} lines  ({} below threshold, {} via Lens)",
            f"{report.zone_name:<20}",
            f"{report.subs:>4}",
            report.low_conf,
            report.lens_fixed,
        ))
    if result.lens_note:
        print(trf("  Lens warning: {}", result.lens_note))

    if profile:
        import time
        started_write = time.perf_counter()
    written = write_outputs(result, preset, cfg, args.video)
    if profile:
        profile.rows["write_outputs"]["seconds"] += time.perf_counter() - started_write
        profile.rows["write_outputs"]["count"] += len(written)
        state["status"] = "complete"
    for path in written:
        print(trf("Written: {}", path))
    print(trf("Total: {} lines in {} s", result.total(), f"{result.elapsed:.1f}"))
    if getattr(result, "phase_times", None):
        from qiroocr.extraction.runner import phase_summary
        print(tr("Time per phase:"))
        for row in phase_summary(result.phase_times, result.elapsed):
            print(row)
    return 0
