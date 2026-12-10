"""Pruebas unitarias e integración ligera para soporte multi-idioma y español (ES)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _render_es_band(text: str, w: int = 960, h: int = 120, font_size: int = 44) -> np.ndarray:
    bg = np.full((h, w, 3), (28, 34, 42), dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = None
    for cand in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            font = ImageFont.truetype(cand, size=font_size)
            break
    if font is None:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = max(12, (w - tw) // 2 - bbox[0])
    y = max(8, (h - th) // 2 - bbox[1])
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            if dx or dy:
                draw.text((x + dx, y + dy), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def test_onnx_ocr_language_routing_and_spanish_charset() -> None:
    from qiroocr.extraction import onnx_ocr

    assert onnx_ocr.normalize_lang("ES") == "es"
    assert onnx_ocr.normalize_lang("es-419") == "es"
    assert onnx_ocr.normalize_lang("spanish") == "es"
    assert onnx_ocr.normalize_lang("zh-cn") == "ch"
    assert onnx_ocr.supports_lang("es")
    assert onnx_ocr.supports_lang("ru")
    assert onnx_ocr.supports_lang("korean")

    assert onnx_ocr.rec_model_kind("es") == "rec_latin"
    assert onnx_ocr.rec_model_kind("fr") == "rec_latin"
    assert onnx_ocr.rec_model_kind("en") == "rec_en"
    assert onnx_ocr.rec_model_kind("ch") == "rec"
    assert onnx_ocr.rec_model_kind("ch", "mobile") == "rec_ch_mobile"
    assert onnx_ocr.rec_model_kind("ru") == "rec_eslav"
    assert onnx_ocr.rec_model_kind("korean") == "rec_korean"

    for key, (name, urls, sha) in onnx_ocr.MODELS.items():
        assert name.endswith(".onnx"), key
        assert len(urls) >= 1 and urls[0].startswith("https://"), key
        assert len(sha) == 64, key

    rec_es = onnx_ocr.OnnxRecognition("CPUExecutionProvider", lang="es")
    assert rec_es.model_kind == "rec_latin"
    for ch in "áéíóúüñÁÉÍÓÚÜÑ¿¡":
        assert ch in rec_es.chars, f"Falta {ch!r} en rec_latin"

    band = _render_es_band("¡Qué extraño! ¿Año nuevo?")
    res = rec_es.predict([band])[0]
    assert "Año" in res["rec_text"] or "nuevo" in res["rec_text"]
    assert res["rec_score"] > 0.7

    # Corrección segura de signos invertidos sin tocar palabras reales ni marcas
    assert onnx_ocr._fix_spanish_inverted_punct("i¡Arriba!") == "¡Arriba!"
    assert onnx_ocr._fix_spanish_inverted_punct("iArmadura divina!") == "¡Armadura divina!"
    assert onnx_ocr._fix_spanish_inverted_punct("iY qué?") == "¿Y qué?"
    assert onnx_ocr._fix_spanish_inverted_punct("iPhone es igual e imponente.") == "iPhone es igual e imponente."


def test_fast_cpu_ocr_spanish_in_process_and_accent_cache() -> None:
    from qiroocr.extraction.paddle_runner import FastCpuOcr, MOBILE_LANGS, OcrPool

    for code in ("ch", "en", "es", "fr", "german", "it", "pt", "ru", "korean"):
        assert code in MOBILE_LANGS

    pool = OcrPool("cpu", in_process=True)
    try:
        assert pool._should_use_in_process("es") is True
        assert pool._should_use_in_process("ru") is True
        eng = pool._ensure_local("es")
        assert eng.lang == "es"
        assert eng.rec.model_kind == "rec_latin"

        band1 = _render_es_band("¿Cómo estás hoy, María?")
        out = pool.batch("es", [band1])[0]
        joined = " ".join(r[1][0] for r in out)
        assert "estás" in joined and "María" in joined, joined
    finally:
        pool.close()

    # Verificar que dos frases que solo difieren en tilde no colisionan en caché
    eng_es = FastCpuOcr(device="cpu", backend="onnx", onnx_device="cpu", lang="es")
    try:
        assert eng_es.cache_diff < 0.04
        b_no = _render_es_band("Esta bien")
        b_yes = _render_es_band("Está bien")
        sig_no = eng_es._signature(b_no, height=36)
        sig_yes = eng_es._signature(b_yes, height=36)
        r_no = eng_es.predict([b_no])[0]["rec_texts"]
        r_yes = eng_es.predict([b_yes])[0]["rec_texts"]
        assert not eng_es._same(sig_no, sig_yes)
        assert r_no == ["Esta bien"] and r_yes == ["Está bien"]
    finally:
        eng_es.close()


def test_cleanup_and_validation_language_spanish() -> None:
    from qiroocr.cleanup import language as cl
    from qiroocr.models import ExtractedSub, Zone
    from qiroocr.extraction.fast_engine import lens_language
    from qiroocr.validation.language import LANGUAGES, language_issue
    from qiroocr.validation.noise import quarantine_visual_noise, reject_flash

    assert "english" in LANGUAGES and "chinese" in LANGUAGES
    assert cl.script_of("º") == "latin"
    assert cl.script_of("ª") == "latin"
    assert cl.script_of("ñ") == "latin"
    assert cl.has_spanish_markers("¿1º?")

    prof_es = cl.profile_for("es")
    for good in ("¡Hola!", "¿Por qué?", "1º", "2ª", "Pingüino", "Año 2026"):
        assert not cl.is_suspicious(good, prof_es), good
    assert cl.is_suspicious("你好世界", prof_es)

    # Validación de idioma en español (acepta 'spanish' y 'english', rechaza 'chinese', sin KeyError en 'other')
    dec_es = [{"language_asked": True, "language": "spanish", "language_probability": 0.96}]
    dec_en = [{"language_asked": True, "language": "english", "language_probability": 0.96}]
    dec_zh = [{"language_asked": True, "language": "chinese", "language_probability": 0.96}]
    dec_other = [{"language_asked": True, "language": "other", "language_probability": 0.96}]
    cfg_es = {"language_check": True, "expected_languages": "es", "language_threshold": 0.85}

    assert language_issue("¡Buenos días!", dec_es, cfg_es) == ""
    assert language_issue("Hola mundo", dec_en, cfg_es) == ""
    assert language_issue("Hola", dec_zh, cfg_es) != ""
    assert language_issue("Hola", dec_other, cfg_es) != ""

    # No cuarentenar palabras cortas españolas (V, Y, A, Sí, Él, Tú, 1º)
    weak = [{"frame": f, "has_text": 0.05, "kind": "empty", "kind_probability": 0.82} for f in (9, 10, 11)]
    for word in ("Y", "A", "V", "Sí", "No", "Él", "Tú", "1º", "2ª"):
        sub_es = ExtractedSub(zone_id="z", zone_name="Z", style_name="D", frame_start=10, frame_end=11, best_frame=10, text=word, confidence=0.92)
        assert not quarantine_visual_noise(sub_es, weak, {"language_check": True, "expected_languages": "es"})
        assert not sub_es.deleted

    # Pero las líneas chinas con basura latina sí se siguen cuarentenando
    sub_art = ExtractedSub(zone_id="z", zone_name="Z", style_name="D", frame_start=10, frame_end=11, best_frame=10, text="V", confidence=0.92)
    assert quarantine_visual_noise(sub_art, weak, {"language_check": True, "expected_languages": "ch"})
    assert sub_art.validation_status == "quarantined"

    # Destello con marcador español y buena confianza no dispara flash_symbol_or_digit_spark
    sub_qy = ExtractedSub(zone_id="z", zone_name="Z", style_name="D", frame_start=10, frame_end=10, best_frame=10, text="¿Y?", confidence=0.86)
    strong_dlg = [{"frame": 10, "has_text": 0.85, "kind": "dialogue", "kind_probability": 0.88}]
    assert not reject_flash(sub_qy, strong_dlg, {"reject_flash": True})

    assert lens_language(Zone(lang="es-419"), type("C", (), {"globals": {"lang": "ch"}})()) == "es"


def test_qiro_judge_spanish_routing_and_short_rescue() -> None:
    from qiroocr.validation.qiro_judge import QiroJudgeClient

    with tempfile.TemporaryDirectory() as tmp:
        client = QiroJudgeClient({"backend": "qirojudge", "cache_dir": tmp, "lang": "es"})
        assert client.ping().startswith("QiroJudge-Vision-v")
        crop_es = _render_es_band("¡Sí, maestro!", w=560, h=110, font_size=38)
        crop_short = _render_es_band("Sí", w=384, h=96, font_size=40)
        blank = np.zeros((96, 384, 3), dtype=np.uint8)
        decs = client.inspect_batch([
            (crop_es, ["¡Si, maestro!", "¡Sí, maestro!"], "es"),
            (crop_short, ["Sí"], "es"),
            (blank, ["Hola"], "es"),
        ])
        assert decs[0]["has_text"] >= 0.5 and decs[0]["text"] != ""
        assert decs[1]["has_text"] >= 0.5 and decs[1]["text"] == "Sí"
        assert decs[2]["kind"] == "empty" and decs[2]["text"] == ""
