# QiroJudge, OneJev y Google Lens

Por defecto, QiroOCR v4.1.0 valida las lecturas dudosas y los rótulos de forma local en CPU mediante los clasificadores incluidos **QiroJudge Vision** (`models/qiro_judge_vision.onnx`) y **QiroSign Vision** (`models/qiro_sign_vision.onnx`), sin necesidad de descargar servidores externos.

Para flujos avanzados, QiroOCR también admite **OneJev** local (modelos GGUF con `llama.cpp` mediante `setup_onejev.ps1` en `venv-onejev`), **Google Lens** en un entorno aislado (`setup_lens.bat` en `venv-lens`) y **Gemini Decision**. Revisa los términos y licencias de cada modelo antes de usarlo.

Google Lens es opcional y remoto: los recortes de imagen salen del equipo hacia Google mediante un cliente no oficial, por lo que la disponibilidad y los resultados pueden variar. En el flujo principal relee líneas de baja confianza y permite reintentar los fallos sin repetir el OCR. Al vivir en su propio entorno (`venv-lens`), sus dependencias no entran en conflicto con el entorno OCR principal; nunca instales `requirements-lens.txt` en `venv-gpu`.

Evaluador: `venv-gpu\Scripts\python.exe scripts\eval_onejev_lens.py --pred X.ass --ref REF.ass [--start --end] [--details d.csv]`. [English version](README_ONEJEV_LENS.md). Consulta la [arquitectura](docs/ARCHITECTURE.md) y los [avisos de terceros](THIRD-PARTY-NOTICES.txt).

## Gemini Decision (sin GPU local)

**Ajustes → Validación → Modelo de decisión** también incluye **Gemini Decision** (`POST /v1beta/decisions`). Envía recortes de subtítulos a la API de Gemini usando tu clave guardada en **Ajustes → Gemini** (CLI: `--decider gemini`).

En el nivel gratuito (~50.000 tokens de entrada/minuto, ~1.100 tokens por imagen), el límite efectivo es de unas ~38 consultas/minuto (~22 en consultas de dos imágenes del motor rápido), y QiroOCR regula automáticamente la cadencia. Para ejecuciones rápidas sin esperas, se recomienda **QiroJudge** u **OneJev** local salvo que uses un plan de pago.
