# QiroJudge, OneJev, and Google Lens

By default, QiroOCR v4.1.0 validates ambiguous readings and sign crops locally using the bundled **QiroJudge Vision** (`models/qiro_judge_vision.onnx`) and **QiroSign Vision** (`models/qiro_sign_vision.onnx`) classifiers on CPU, so local visual validation works immediately without installing external servers.

For heavier validation or alternative workflows, QiroOCR also supports optional local **OneJev** (`llama.cpp` GGUF models via `setup_onejev.ps1` into `venv-onejev`), isolated **Google Lens** (`setup_lens.bat` into `venv-lens`), and **Gemini Decision**. Consult each backend's model card and terms before use.

Google Lens is optional and remote. Subtitled line crops are transmitted to Google through an unofficial client, so availability and results can change. In the Paddle workflow it rereads low-confidence lines, and failed calls can be retried without re-running OCR. Because `chrome-lens-py` can conflict with older dependency pins in main OCR environments, Lens runs inside its own isolated virtual environment (`venv-lens`).

Evaluator script: `venv-gpu\Scripts\python.exe scripts\eval_onejev_lens.py --pred X.ass --ref REF.ass [--start --end] [--details d.csv]`. [Spanish version](README_ONEJEV_LENS.es.md). See [architecture](docs/ARCHITECTURE.md) and [third-party notices](THIRD-PARTY-NOTICES.txt).

## Gemini Decision (no local GPU needed)

**Settings → Validation → Decision model** also includes **Gemini Decision** (`POST /v1beta/decisions`). It sends subtitle crops to Google's Gemini API using the key stored in **Settings → Gemini** (CLI: `--decider gemini`).

Note on free-tier rate limits (measured at ~50,000 input tokens/minute, ~1,100 tokens/image): the free tier allows ~38 image queries/minute (~22 with two-image fast-engine queries), so QiroOCR throttles requests automatically. Keep local **QiroJudge** or **OneJev** selected for fast unattended runs unless using a paid quota.
