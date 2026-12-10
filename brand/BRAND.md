# QiroOCR brand guide

QiroOCR extracts hard-coded (burned-in) subtitles from video and turns them into editable subtitle
files. The identity should feel **precise, calm and technical**: a tool a subtitler trusts for hours.

## Logo

The mark is a rounded app tile holding a **Q** built from two ideas:

- the three corner brackets of a **scan frame** (the fourth corner is replaced by the Q's tail), and
- a ring with a **caption line** as its tail: the subtitle the program reads.

| File | Use |
| --- | --- |
| `qiro-mark.svg` | App icon, avatar, favicon, any square space |
| `qiro-logo-horizontal.svg` | Headers, README banner, installer, on **dark** backgrounds |
| `qiro-logo-horizontal-light.svg` | Same, on **light** backgrounds |
| `qiro-logo-stacked.svg` / `-light.svg` | Splash screen, posters, social cards |
| `qiroocr.ico` | Windows icon (16 to 256 px) |
| `png/` | Pre-rendered PNGs (mark 16 to 1024 px, lock-ups at 1200 px wide) |

Regenerate everything with `python brand/build_logos.py` and `python brand/render.py` (`PySide6` with `QtSvg` required for `render.py`).

**Clear space:** keep at least one third of the tile's width free on every side.
**Minimum size:** mark 16 px; horizontal lock-up 120 px wide.
**Do not:** recolour the tile, stretch it, add shadows or outlines, rotate it, or set the wordmark in another font.

## Wordmark

"Qiro" in white (or ink on light backgrounds) and "OCR" in amber, set in
**Inter SemiBold** (SIL Open Font License 1.1). Written in text as **QiroOCR**: one word, capital Q, O, C and R.

## Colour

| Token | Hex | Role |
| --- | --- | --- |
| Ink | `#111113` | Deepest brand surface, wordmark on light |
| Graphite | `#2B2B30` | Hero surfaces, tile start |
| Amber | `#F0B429` | Signature colour: focus, selection, primary actions |
| Amber light | `#FFC94D` | Hover |
| Green | `#5CC489` | Success |

The application is **dark only**. Surfaces step up from `canvas` (`#0A0A0B`) to `panel_hi`
(`#2B2B30`); a surface is lighter the closer it is to the user (dialogs and menus above the window,
hover above idle). Use amber for anything interactive and green only for "good / done". Warning
(`#F5B93A`) and danger (`#E5484D`) are reserved for status. The full set, including table row tints,
is in `tokens.json` and mirrored in `src/qiroocr/theme.py`.

## Typography

- **Brand and headings:** Inter (logo, README, website). Fallback: Segoe UI.
- **Interface:** Segoe UI Variable Text / Segoe UI, 12 px; titles 15 px semibold; section headings
  10 px bold, upper case, letter-spaced.
- **Code and timecodes:** Cascadia Mono / Consolas.

## Shape and spacing

Controls use a 6 px corner radius, cards and panels 8 px, the app tile 116 / 512 of its width.
Spacing scale: 4, 8, 12, 16, 24, 32 px. Borders are 1 px; focus is shown by the amber border, never by glow.

## Voice

Plain, specific, short. Sentence case for labels and buttons, Title Case for dialog titles only.
Say what happened and what to do next; never blame the user. English is the source language and
Spanish is a translation (see `src/qiroocr/i18n/`).
