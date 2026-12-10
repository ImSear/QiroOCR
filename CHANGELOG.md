# Changelog

## v4.1.0 (2026-12-09)

### License & UI Toolkit
- Adopted the **QiroOCR Source-Available Non-Commercial License v1.0** (`LICENSE`): free for personal, academic, and non-profit community subtitle workflows; no commercial use and no external modified redistribution without upstream contribution.
- Migrated the entire desktop UI and installer from the legacy GPL v3 Qt binding to **PySide6-Essentials** (LGPL v3) and updated `THIRD-PARTY-NOTICES.txt`.

### Startup & Window Stability
- Renamed internal Python packages (`src/qiroocr` and `src/qiroocr_fast`), added a compiled native Rust Windows launcher (`tools/launcher/native` -> `QiroOCR.exe`), and introduced lazy heavy imports (`cv2`, `av`, OCR, and Qt modules) to eliminate cold-start delays.
- Kept the top-level `Workspace` window (`HWND`) open cleanly when adding, switching, or closing episode tabs instead of closing and recreating the window.

### Fast v2 Engine, Web Studio & Multilingual Support
- **Fast v2 engine:** Keyframe mask segmentation + local ONNX PP-OCRv5 + QiroJudge Vision (~1.2 min per 20-min 1080p episode on GPU, ~2.2 min on CPU-only, 100 % offline, ~99.2 % exact text).
- Added **QiroOCR Web Studio** (`python -m qiroocr.web`) with chunked upload, browser frame preview, background job queue, automatic video TTL cleanup, and `.ass`/`.srt` downloads.
- Added native multilingual OCR routing and accent-aware caching (Spanish with automatic inverted-punctuation fixing, English, Japanese, Korean, Cyrillic, Latin, Arabic, Devanagari) plus hardware performance profiles (`Automatic`, `Maximum`, `Balanced`, `Laptop`).

### Video Playback, Scrubbing & Subtitle Preview
- Replaced coarse scrubbing with **SnapCue-style frame-exact PTS seeking** and GOP history ring buffer, idle prefetching, cached scaled `QPixmap` rendering, and unified `SeekSlider` behavior across `MainWindow` and `SubtitleEditor`.

### Auto Dialogue Zone & Subtitle Actions
- Added fast CPU **Auto-detect zone** (`src/qiroocr/extraction/auto_zone.py`, GUI button in Prepare view, and CLI `--auto-zone` flag) to locate hardsub dialogue regions in seconds without GPU dependencies.
- Added direct **Open `.ass` / `.srt`** buttons from the results bar, extraction summary dialog, and `SubtitleEditor` to open exported subtitles in the user's system default application.

### Extraction Accuracy & Local Visual Validators
- Improved dialogue line separation and anti-merge postprocessing for recentered cues, sustained stage transitions, distinct short pairs, and slash/punctuation OCR artifacts while preserving legitimate single-line continuity.
- Bundled lightweight local ONNX classifiers (**QiroJudge Vision** and **QiroSign Vision**) and made `qirojudge` the default CPU-safe local validation backend, alongside optional OneJev (`venv-onejev`), isolated Google Lens (`venv-lens`), and optional Gemini review.

### English-First Codebase & Installer v4.1.0
- Standardized the primary application UI, CLI help, logs, errors, code comments, docstrings, web UI, tests, and Windows installer (`tools/installer/`) to English with full Spanish localization via `src/qiroocr/i18n/es.json`.
- Updated the Windows installer (`tools/installer/`) to v4.1.0 (`QiroOCR-Setup.exe`) with English default language, plain readable `src/` packaging, license notice display, `venv-lens` isolation, and `Uninstall QiroOCR.exe`.

### Benchmark correction & fixes (2026-12-10)
- Re-measured **Complete** on GPU in clean processes: **1.43 min per episode** (90 s and 81 s), not 11.7 min. The earlier figure came from running Complete in the same benchmark process right after Fast.
- Complete now frees the GPU sessions the Fast engine keeps cached (about 6 GB of VRAM on CUDA) before it starts. Running Fast and then Complete in the same app session took about twice as long without it (`tests/test_fast_engine_cache.py`).
- The Fast engine now restores OpenCV's thread count when it returns, so a later run in the same process is not left on one thread (`tests/test_fast_cv_threads.py`).
- Fixed `QiroOCR-Setup.exe` closing right after launch under PySide6 6.12: the wizard's side panel had no owner and was garbage-collected, and the last page was stored in an attribute that shadowed `QDialog.done()`.
- Removed the legacy v3 row from the README benchmark and labelled the VideOCR / video-subtitle-extractor rows as measured on a different 2-episode set.
