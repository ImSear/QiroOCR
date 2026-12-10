# Contributing

QiroOCR uses Python 3.11 on Windows and Linux. For NVIDIA GPU setup on Windows run `setup_gpu.ps1`; for CPU-only environments (Windows or Linux) create a Python 3.11 virtual environment and install `requirements-cpu.txt` and `requirements.txt`. Set `PYTHONPATH` to `src`, then launch with `python -m qiroocr`. Optional local OneJev and Google Lens environments are documented in [README_GPU.md](README_GPU.md) and [README_ONEJEV_LENS.md](README_ONEJEV_LENS.md). Never commit local config, session JSONs, videos, or API credentials.

## Building & Testing

Run automated checks and headless tests from the repository root:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
python scripts/check_i18n.py
python scripts/check_language.py
python -m pytest -p no:cacheprovider -q
```

On Linux:

```bash
export PYTHONPATH=src PYTHONUTF8=1 QT_QPA_PLATFORM=offscreen
python scripts/check_i18n.py
python scripts/check_language.py
pytest -p no:cacheprovider -q
```

Some optional integration tests or helper scripts require optional virtual environments (`venv-onejev`, `venv-lens`), network access, or user media fixtures; always report any skipped checks and prerequisites clearly in pull requests.

## Native Launcher (Windows)

The fast Windows launcher lives in [tools/launcher/native](tools/launcher/native) (Rust). Build it with:

```powershell
cd tools\launcher\native
cargo build --release
```

## Coding & Localization Rules

- Write code, comments, docstrings, logs, errors, and UI source strings in English. Avoid non-English literals in source code outside `src/qiroocr/i18n/` and explicit language-handling helpers or tests.
- Keep persisted session and config identifiers in English; preserve legacy mapping rules in `session.py` when updating identifiers.
- Desktop UI components use `PySide6-Essentials` (LGPL v3); keep third-party attributions accurate in [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
- To add or update a UI translation, copy `src/qiroocr/i18n/es.json` to your target language code, translate values while preserving English keys and placeholders, register it in `SUPPORTED` inside `src/qiroocr/i18n/core.py`, and add it to the Settings language selector. See [translation details](src/qiroocr/i18n/README.md).

## Licensing

QiroOCR is licensed under the [QiroOCR Source-Available Non-Commercial License v1.0](LICENSE).
External redistribution of modified versions or derivative forks outside upstream pull requests to `https://github.com/ImSear/QiroOCR` is not permitted. By submitting a pull request, you grant the project copyright holder an irrevocable, perpetual, royalty-free right to include, maintain, and distribute your contribution under the QiroOCR License.
