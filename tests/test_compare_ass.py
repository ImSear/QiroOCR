import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("compare_ass", Path(__file__).resolve().parents[1] / "scripts" / "compare_ass.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def write_ass(path, rows):
    lines = ["[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    lines += [f"Dialogue: 0,{start},{end},{style},,0,0,0,,{text}" for start, end, style, text in rows]
    path.write_text("\n".join(lines), encoding="utf-8")
    return mod.read_ass(path)


def test_comparisons(tmp_path):
    a = ("0:00:01.00", "0:00:02.00", "Default", "hola")
    b = ("0:00:03.00", "0:00:04.00", "Default", "adiós")
    ref = write_ass(tmp_path / "ref.ass", [a, b, ("0:00:01.00", "0:00:02.00", "Names", "nombre")])
    def result(rows):
        return mod.compare(write_ass(tmp_path / "candidate.ass", rows), ref)
    assert result([a, b])["veredicto"] == "OK"
    changed = result([(*a[:3], "holo"), b])
    assert changed["ediciones"] == 1 and changed["exactas"] == 1 and changed["veredicto"] == "NO"
    assert result([a])["omitidas"] == 1
    assert result([a, b, ("0:00:05.00", "0:00:06.00", "Default", "extra")])["de_mas"] == 1
    shifted = result([("0:00:01.03", "0:00:02.03", "Default", "hola"), b])
    assert shifted["inicio"]["lineas_ge_1_frame"] == 1 and shifted["fin"]["lineas_ge_1_frame"] == 1
