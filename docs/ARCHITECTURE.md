# Architecture

The desktop interface configures zones, styles, and extraction settings (with fast native launch via `tools/launcher/native` and lazy module imports), then `extraction/runner.py` coordinates extraction across episodes inside a single stable `Workspace` window.

## Extraction Pipeline (Paddle / ONNX Path)

1. **Auto-zone (optional):** `extraction/auto_zone.py` samples frames on CPU and detects hardsub dialogue bounding boxes in seconds (GUI **Auto zone** button or CLI `--auto-zone`).
2. **OCR pass & merging:** `extraction/pipeline.py` samples configured video regions in one pass, skips gaps between time ranges, and runs OCR (`paddle_runner.py` / `onnx_ocr.py`). `extraction/postprocess.py` handles Traditional/Simplified folding for comparison (`t2s_table.py`), recentered-cue splitting, stage transitions, and anti-merge deduplication.
3. **Credits & fade residue:** `extraction/credits.py` flags off-axis credits and trailing fade ghosts before optional validation calls.
4. **Validation:** When enabled, boundary refinement and visual verification run via `validation/runner.py` using the bundled local ONNX classifier (`qirojudge` / `validation/qiro_judge.py`) by default, or optional OneJev / Gemini Decision backends, followed by duplicate cleanup.
5. **Remote review & grouping:** Optional isolated Google Lens worker (`lens/`) rereads low-confidence crops; `cleanup/` checks language consistency; optional `gemini/` reviews dialogue and/or signs; `extraction/grouping.py` consolidates fragmented bursts; output writers generate `.ass` and `.srt` (with system default app open support).

The `fast` engine is a separate visual-change path using QiroJudge / OneJev and Lens-oriented reading. Checkpoints in `session.py` allow interrupting and resuming long extractions.

## Module Map

| Module | Responsibility |
| --- | --- |
| `extraction/auto_zone.py` | Fast CPU automatic dialogue region detector |
| `extraction/pipeline.py`, `paddle_runner.py`, `onnx_ocr.py`, `fast_engine.py` | Video sampling, CUDA/DirectML/CPU OCR, and fast engine |
| `extraction/runner.py`, `postprocess.py`, `credits.py`, `grouping.py`, `t2s_table.py` | Orchestration, anti-merge logic, filtering, and burst grouping |
| `extraction/playback.py`, `frame_view.py`, `seek_slider.py` | SnapCue-style PTS-exact seeking, GOP buffer, and cached preview drawing |
| `validation/` | Boundary refinement, QiroJudge/QiroSign ONNX & OneJev backends, noise checks |
| `lens/` | Crop creation, isolated `venv-lens` worker, and Google Lens client |
| `cleanup/`, `gemini/` | Language cleanup and optional remote Gemini review |
| `session.py`, `config.py`, `models.py` | Persistence, checkpoints, recovery, presets, and data models |
| `workspace.py`, `main_window.py`, `editor_dialog.py`, `settings_dialog.py`, `i18n/` | Multi-episode tabs, live overlay editor, settings, and localization (`en`/`es`) |
| `web/` | QiroOCR Web Studio HTTP server, job manager, and browser UI |
