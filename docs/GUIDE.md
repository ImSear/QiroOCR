# QiroOCR user guide

[Español](GUIA.es.md) · [Back to README](../README.md)

- [The window](#the-window)
- [1. Prepare: zones, segments and styles](#1-prepare-zones-segments-and-styles)
- [2. Extract](#2-extract)
- [3. Results: review the lines](#3-results-review-the-lines)
- [4. Editor](#4-editor)
- [Several episodes: tabs and production queue](#several-episodes-tabs-and-production-queue)
- [Sessions and recovery](#sessions-and-recovery)
- [Output files](#output-files)
- [Web Studio](#web-studio)
- [Settings](#settings)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Command line](#command-line)
- [Troubleshooting](#troubleshooting)

## The window

Each episode opens in its own tab. The top bar switches between three views — **Prepare** (F2), **Results** (F3) and **Editor** (F4) — and holds the preset selector, **Manage…**, **Summary** and **Settings**. The video is always on the left; the transport bar under it moves through the video.

## 1. Prepare: zones, segments and styles

![Prepare view](screenshots/prepare.png)

1. **Open video** (Ctrl+O). MKV, MP4 and other formats read by FFmpeg are supported, including variable frame rate, with frame-exact PTS seeking and cached preview rendering.
2. **+ Add zone** (or click **Auto-detect** to automatically locate burned-in dialogue bands on CPU) and adjust the rectangle over the subtitles on the frame.
   - Drag the body to move it and the eight handles to resize it; arrow keys move it by 1 px (Shift: 10 px, Ctrl: resize). You can also type `X / Y / W / H`.
   - Delete removes the selected zone. **Include** turns a zone off without deleting it.
3. Add as many zones as you need — dialogue at the bottom, songs or notes at the top. Every zone is cropped from the same decoded frame, so more zones do not mean more passes over the video.
4. **Time.** By default every zone uses the global range (the *Start* and *End* above the zones; **Mark start (I)** and **Mark end (O)** take the current frame). Untick **Global time** to give a zone its own range, and use **+ Add segment** for several segments, for example `00:02:00–00:20:00` and `00:23:00–00:30:00`.
   - Gaps between segments are skipped, not decoded: two short segments cost what they last.
   - Segments are sorted and overlapping ones are merged when the extraction starts.
   - An end of `00:00:00` means "until the end of the video" (only for the last segment).
5. **Style.** The **Aa** button of each zone opens its ASS style: font, size, colours, outline, shadow, alignment and margins. *Import from Aegisub…* lists your Aegisub catalogs with a preview; *Save to Aegisub…* writes the style back. By default the style takes the zone's name; once you name it yourself, the name no longer follows the zone. **Sign style…** sets the style used for detected signs.

![Zone style](screenshots/style.png)

**Presets.** A preset is the set of zones and styles of a series. **Manage…** creates, duplicates, renames, deletes, imports and exports presets (`.json`), and exports all their styles to Aegisub at once. Each preset remembers its resolution: when you open a video with a different one, QiroOCR offers to rescale the zones.

## 2. Extract

Press **Extract** (Ctrl+E). The status bar shows the current phase, progress and device. **Stop** keeps everything extracted so far.

The phases, in order:

1. **OCR** — PaddleOCR or ONNX Runtime (or the fast QiroJudge / OneJev + Lens engine) reads each zone; repeated frames are reused instead of read again.
2. **Merge and timing** — readings are grouped into lines (handling recentered cues and sustained stage changes without unintended merges), and start and end frames are refined around each change.
3. **Signs** — optional full-frame sweep for signs and titles (with bundled QiroSign Vision).
4. **Validation** — local validation with the bundled QiroJudge Vision ONNX classifier (~4 MB, CPU), optional OneJev, or Gemini Decision (see [Settings → Validation](#validation)).
5. **Google Lens** — optional re-reading of low-confidence lines.
6. **Clean-up and grouping** — removes text in the wrong script and joins phrases the OCR split.
7. **Gemini** — optional text review and sign search.

**Summary** shows, for the last extraction, how many lines each phase confirmed, changed or removed, and how long it took.

![Summary](screenshots/summary.png)

## 3. Results: review the lines

![Results view](screenshots/results.png)

- **Selecting a line jumps the video to its first frame**, so you can check it against the picture.
- **Show subtitle** draws the subtitles over the video with their real style. They follow playback; when two zones are on screen at once both are drawn. Drag the selected subtitle to move it, or its corner handle to resize the font: the change is written to the preset's styles.
- **Row colours:** green = high confidence or confirmed · amber = uncertain, engines disagree, or edited by hand · red = very low confidence or flagged for review.
- **Filters:** zone, *Type* (dialogue or sign), *Validation* (confirmed, review, pending, failed) and **Uncertain only**.
- **Two readings.** When Google Lens read something different from PaddleOCR, the *Source* column shows `⇄`: click to switch. **Lens for all** and **PaddleOCR for all** apply the choice in bulk. Both readings are always kept.
- **Original** restores a line's text and metadata as extracted.
- **Nothing is really deleted.** Lines removed by clean-up, grouping or validation stay in the table: tick **Deleted** to see them struck through and **Restore** to bring them back.
- **Sort** by clicking any header; files are always written in time order.
- **Select several lines** (Ctrl/Shift) to **Group** them into one (choosing which text wins) or **Delete** them.
- **Suggestions (N)** lists split phrases that were not merged automatically; accept or reject each one.
- **Retry Lens (N)** appears when some Lens calls failed; it resends only those lines.
- **Clean up** runs the language clean-up again without repeating the OCR.
- **Save files** (Ctrl+S) writes the `.ass` and `.srt` with your corrections.
- **Open subtitle** opens the generated `.ass` or `.srt` directly in your system default application (also available inside **Summary** and **Editor**).

## 4. Editor

![Editor view](screenshots/editor.png)

An Aegisub-style editor for the final pass: the video with the subtitle on top, the line grid, and the text, start, end, duration and characters per second of the current line.

- **[** / **]** (or Ctrl+3 / Ctrl+4) set the start or end at the current frame.
- **Split** (Ctrl+D), **merge** (Ctrl+M), **duplicate** (Ctrl+Shift+D), **insert** (Insert) and **delete** (Delete) lines.
- **Shift lines** (Ctrl+I) moves the selected lines by a time or a number of frames.
- **Snap end to next** (Ctrl+Shift+S) closes small gaps; **Play line** (Ctrl+P) plays only the current line.
- Full undo and redo (Ctrl+Z / Ctrl+Y). **Open subtitle** opens the current `.ass` or `.srt` in your default app; **Shortcuts** shows the complete list; **Back** returns to the results.

## Several episodes: tabs and production queue

**+ New episode** (Ctrl+T) opens one or more videos inside the same persistent top-level window, each in its own tab with its own zones, results and session. Tick **Same settings in all tabs** to make every tab use the first tab's presets, zones and settings, which is convenient for a whole season.

**Add to queue** / **Add all to queue** put episodes in the **Production queue** (Ctrl+Shift+Q). The queue extracts one episode at a time on the OCR device while later stages of the previous episode keep running. Reorder it with **▲ Up** / **▼ Down**, pause it, jump to an episode's tab or clear finished items.

![Production queue](screenshots/queue.png)

## Sessions and recovery

Progress is saved automatically to `sessions/`: every 20 seconds during OCR (configurable), at the end of each phase, after manual corrections, when you stop and when you close the window. Opening the same video again offers to:

| Situation | Options |
|---|---|
| Stopped during OCR | **Continue from there** · Recover only what was extracted · Start over |
| Finished, or stopped in a later phase | **Recover** · Ignore |

"Continue from there" resumes at the next frame instead of repeating the video; the result is the same as an uninterrupted run. Sessions keep both readings, confidence, deleted lines with their reason, review marks and Lens status, so after recovering you can still switch sources, restore lines and retry Lens. There is one file per video and preset; the ten most recent are kept.

## Output files

- **`<video>.ass`** — one real style per zone, signs with their position, and the video linked in `[Aegisub Project Garbage]` so Aegisub opens it with the video loaded.
- **`<video>.srt`** — every zone together, plain text.

Choose the formats and folder (next to the video, or a fixed folder) in **Settings → Output**.

## Web Studio

QiroOCR v4.1.0 includes a local HTTP Web Studio with a browser UI and background job queue:

```powershell
$env:PYTHONPATH = 'src'
venv-gpu\Scripts\python.exe -m qiroocr.web --host 127.0.0.1 --port 4790 --data-dir web_data
```

Open `http://127.0.0.1:4790` in your browser to submit jobs, follow progress, and download `.ass` / `.srt` results.

## Settings

![Extraction settings](screenshots/settings-extraction.png)

### General
The interface language defaults to English (switchable to Spanish in Settings; the app restarts to apply it) alongside the most-used options from every page.

### Extraction
- **Language** of the subtitles (multilingual OCR supporting Simplified/Traditional Chinese, Japanese, Korean, English, Spanish, French, German, Russian, and more; each zone can override the global language).
- **Engine:** *PaddleOCR* / ONNX Runtime (complete engine) or *Fast (QiroJudge Vision + Google Lens)* (supports selective validation and an offline ONNX mode with zero remote calls).
- **Performance profile:** `auto`, `max`, `balanced`, or `laptop` to scale workers and batches for your hardware.
- **OCR models:** *Automatic*, *Accurate (server)* or *Fast* (light detector, many times faster on the processor). **Fast OCR acceleration:** processor (ONNX Runtime), graphics card through DirectML, or PaddleOCR.
- **Device:** Automatic, GPU or CPU, and **Diagnose GPU**.
- Minimum confidence, similarity between frames, merging of duplicates, frames to skip, similar-image thresholds and brightness filter.
- **Detect signs** (`QiroSign Vision`, bundled ~4.6 MB CPU classifier) with full-video or custom time ranges and configurable sampling intervals.

### Validation

![Validation settings](screenshots/settings-validation.png)

- **Use visual validation** and select the decision model: **QiroJudge Vision** (default bundled ~4 MB ONNX classifier running on CPU), optional OneJev (`0.8B` / `4B`), *Gemini Decision*, or a custom GGUF model or server.
- **Review mode:** *Full* checks every line; *Selective* checks only flashes and uncertain cases, with the same result in our tests and less time.
- **Check the visible language**, **Set aside isolated symbols and letters without visual evidence**, **Auto-correct using visual validation**, and what to do if the model fails (pause or continue).
- **Test QiroJudge** / **Test OneJev** and **Check requirements** verify the configured validation backend on sample crops.

### Lens and Gemini

![Lens and Gemini settings](screenshots/settings-lens-gemini.png)

- **Use Google Lens:** confidence threshold (lines below it are re-read; 100 % re-reads all), call limit and delay, crop options, retries, waiting time and when to give up. **Test connection** checks the worker.

  > PaddleOCR's confidence measures how sure it is, not whether it is right: a wrong reading can have 97 %. Raise the threshold (95–100 %) to catch more errors at the cost of more calls.

- **Use Gemini:** API key (**Test key**), model, *Fix errors in the dialogue text*, *Add missing signs*, source (video uploaded at the start, or single frames) and range (same as extraction, whole video, or custom ranges). Optionally save what Gemini detected as `.gemini.ass`.

If a remote service fails, extraction continues with the local result and the affected lines stay pending for a retry.

### Output
Formats (styled `.ass`, plain `.srt`), sign format (simple or exact position), destination folder and automatic session saving (interval, number kept, partial files).

### Advanced
- **Clean up after extraction:** detects lines whose script is not the expected one (numbers do not count), re-reads them with Lens and then corrects, deletes (reversibly) or marks them for review.
- **Find split phrases:** joins events of a few frames that belong to the same phrase, choosing the reading that contains the others. *Merge split dialogue using the video* checks every frame of short gaps before joining identical readings. *Show merge suggestions* sends uncertain cases to **Suggestions**.

Each zone can override the language and the global thresholds; empty fields inherit the general values.

## Keyboard shortcuts

| Action | Shortcut |
|---|---|
| Open video / new episode tab | Ctrl+O / Ctrl+T |
| Extract · Save files | Ctrl+E · Ctrl+S |
| Prepare · Results · Editor | F2 · F3 · F4 |
| Play / pause | Space |
| One frame back / forward | ← / → |
| 10 s back / forward | Shift+← / Shift+→ |
| Previous / next subtitle | Ctrl+← / Ctrl+→ |
| Mark start / end at the current frame | I / O |
| Go to start / end | Shift+I / Shift+O |
| Production queue | Ctrl+Shift+Q |

Shortcuts give way to the focused widget when it needs the key (typing a space in a name, arrow keys inside the table). Editor shortcuts are listed in [Editor](#4-editor).

## Command line

```powershell
$env:PYTHONPATH = 'src'
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episode.mkv" --preset "My series"
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episode.mkv" --auto-zone --device cpu --no-lens
venv-gpu\Scripts\python.exe -m qiroocr --cli --video "episode.mkv" --zone 800,1830,2240,190 --start 00:02:20 --end 00:20:45
```

Useful options: `--engine paddle|completo|fast`, `--profile auto|max|balanced|laptop`, `--auto-zone`, `--no-validation`, `--decider qirojudge|onejev-0.8b|onejev-4b|gemini`, `--lens` / `--no-lens`, `--gemini` / `--no-gemini`, `--signs` / `--signs-only` / `--sign-interval <s>` / `--no-signs`, `--normalize-script none|simplified`, `--out <folder>`, `--srt-only`, `--device auto|gpu|cpu`, `--ocr-backend auto|onnx|paddle`, `--ocr-onnx-device auto|dml|cpu`. Run `--help` for the full list.

## Troubleshooting

- **Errors** are written to `crash.log` next to the app with the full traceback, native crashes included. `RUN-debug.bat` starts the app with a console.
- **The graphics card is not used:** Settings → Extraction → **Diagnose GPU**, and `reports\paddle-worker.log`.
- **OneJev does not start:** Settings → Validation → **Check requirements**, and `reports\onejev-*.log`. Bundled **QiroJudge** runs directly via CPU ONNX Runtime without an external server.
- **Lens fails:** run `setup_lens.bat` again. Lens lives in its own environment (`venv-lens`) because its dependencies conflict with other OCR stacks — never install `chrome-lens-py` into `venv-gpu`.
