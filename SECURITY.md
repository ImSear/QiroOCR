# Security Policy

## Reporting a Vulnerability

If you discover a security issue in QiroOCR (for example in the installer, native launcher, credential handling, FFmpeg/PyAV media decoding, or model loading), please report it privately to the maintainer before disclosing it publicly.

Use GitHub Private Vulnerability Reporting on [ImSear/QiroOCR](https://github.com/ImSear/QiroOCR/security/advisories/new) or open an issue without posting exploit payloads or private media files.

## Privacy & Credentials

- QiroOCR runs completely offline by default (PaddleOCR + ONNX Runtime + local QiroJudge/QiroSign classifiers).
- Optional remote features (**Google Lens** and **Gemini**) are disabled unless explicitly enabled by the user.
- API keys on Windows are stored using the Windows Credential Manager rather than plain-text `config.json`.
- Never attach private videos, personal session JSON files, or API keys to bug reports.
