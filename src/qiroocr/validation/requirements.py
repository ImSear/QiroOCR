"""Check whether a decision model is usable: files, server, response format, and accuracy.

Used from Settings -> Visual validation ("Check requirements") for custom models.
Each requirement returns (name, ok, detail); the model is accepted only if all required checks pass.
"""
from __future__ import annotations
import json
import time
from pathlib import Path

PROBE_DIR = Path(__file__).resolve().parents[1] / "assets" / "validation_probe"
MIN_CORRECT = 5          # out of 6 crops


def _files(cfg):
    from .client import backend_of, custom_of
    if backend_of(cfg) != "custom" or custom_of(cfg).get("mode") == "url":
        return None
    custom = custom_of(cfg)
    gguf = Path(str(custom.get("gguf") or ""))
    if not gguf.is_file() or gguf.suffix.lower() != ".gguf":
        return ("Model file (.gguf)", False, "Does not exist or is not a .gguf file")
    proj = Path(str(custom.get("mmproj") or "")) if custom.get("mmproj") else next(gguf.parent.glob("*mmproj*.gguf"), None)
    if proj is None or not Path(proj).is_file():
        return ("Vision projector (mmproj)", False, "Missing mmproj file: the model needs vision weights")
    adapter = "qev (tokenizer folder)" if (gguf.parent / "tokenizer").exists() else None
    if adapter is None:
        return ("Adapter", False, 'Missing "tokenizer" folder next to the .gguf file')
    return ("Model files", True, f"{gguf.name} + {Path(proj).name} · {adapter}")


def check_model(cfg, progress=None, is_cancelled=None):
    """List of (requirement, ok, detail). ``cfg`` is the validation config dict."""
    import cv2
    from .client import ValidationUnavailable, backend_of, validation_client
    from .runtime import LocalRuntime
    results = []
    say = progress or (lambda text: None)
    files = _files(cfg)
    if files is not None:
        results.append(files)
        if not files[1]:
            return results
    try:
        client = validation_client(cfg, is_cancelled)
    except ValidationUnavailable as exc:
        return results + [("Server address", False, str(exc))]
    is_local_onnx = backend_of(cfg) == "qirojudge"
    runtime = None
    try:
        say("Loading QiroJudge Vision…" if is_local_onnx else "Connecting to server…")
        try:
            name = client.ping()
        except ValidationUnavailable as exc:
            if is_local_onnx or not (exc.unreachable or exc.occupied) or getattr(client, "remote", False):
                raise
            say("Starting local model…")
            runtime = LocalRuntime(cfg, is_cancelled)
            runtime.start()
            name = client.ping()
        endpoint = "Local ONNX" if is_local_onnx else (getattr(client, "url", "local") + (" · remote" if getattr(client, "remote", False) else ""))
        results.append(("Validation model", True, f"{endpoint} · {name}"))
        manifest = json.loads((PROBE_DIR / "manifest.json").read_text(encoding="utf-8"))
        correct, times, shape_ok = 0, [], True
        detail = []
        for i, item in enumerate(manifest):
            say(f"Test crop {i + 1}/{len(manifest)}…")
            image = cv2.imread(str(PROBE_DIR / item["file"]))
            started = time.perf_counter()
            try:
                d = client.inspect(image, item["candidates"], language=False)
            except ValidationUnavailable as exc:
                shape_ok = False
                detail.append(f"{item['file']}: {exc}")
                continue
            times.append(time.perf_counter() - started)
            if item["text"]:
                hit = d["text"] == item["text"] and d["has_text"] >= .5
            else:
                hit = d["has_text"] < .5 or d["text"] == ""
            correct += hit
            detail.append(f"{'✓' if hit else '✗'} {item['text'] or '(empty)'} → {d['text'] or '(none)'} "
                          f"[text {d['has_text']:.2f}, reading {d['reading_probability']:.2f}]")
        fmt = getattr(client, "format", "onnx")
        results.append(("Image response format", shape_ok,
                        f'format "{fmt}"' if shape_ok else "; ".join(detail[-2:])))
        results.append((f"Accuracy on test crops (min {MIN_CORRECT}/{len(manifest)})", correct >= MIN_CORRECT,
                        f"{correct}/{len(manifest)}\n" + "\n".join(detail)))
        if times:
            results.append(("Query latency (info)", True, f"{sum(times) / len(times):.2f} s average"))
    except ValidationUnavailable as exc:
        results.append(("Server", False, str(exc)))
    except Exception as exc:                     # display any unexpected failure without breaking Settings
        from qiroocr.extraction.pipeline import ExtractionCancelled
        if isinstance(exc, ExtractionCancelled):
            raise
        results.append(("Server", False, f"{type(exc).__name__}: {exc}"))
    finally:
        if runtime is not None:
            runtime.close()
    return results


def passed(results) -> bool:
    return bool(results) and all(ok for _, ok, _ in results)
