"""Tests for installer (QiroJudge primary, OneJev optional), Settings, and i18n."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtWidgets import QApplication, QGroupBox  # noqa: E402

from qiroocr.config import AppConfig  # noqa: E402
from qiroocr.i18n import core as i18n_core  # noqa: E402
from qiroocr.settings_dialog import SettingsDialog  # noqa: E402


def _load_installer_module(name: str):
    path = ROOT / "tools" / "installer" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"vse_test_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_settings_validation_qirojudge_and_no_carteles():
    app = QApplication.instance() or QApplication([])
    _ = app
    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig.load(Path(tmp) / "config.json")
        dlg = SettingsDialog(cfg)
        dlg.page._ensure_tab(2)
        dlg.page._nav.setCurrentRow(2)
        dlg.show()

        # Tab heading & groupbox use "Visual validation" rather than "OneJev"
        assert dlg.page._nav.item(2).text() == "Visual validation"
        assert dlg.page._val_on.text() == "Use visual validation"
        assert dlg.page._val_quant.currentData() == "qirojudge"
        assert "QiroJudge Vision" in dlg.page._val_quant.currentText()

        # Signs section completely removed from SettingsDialog
        assert not hasattr(dlg.page, "_signs_on")
        assert not hasattr(dlg.page, "_signs_fast")
        group_titles = [gb.title() for gb in dlg.page.findChildren(QGroupBox)]
        assert "Signs" not in group_titles
        assert "OneJev" not in group_titles
        assert "Visual validation" in group_titles

        # URL and auto-start controls hidden when backend is qirojudge
        assert dlg.page._val_url.isHidden()
        assert dlg.page._val_autostart.isHidden()

        # Explicitly picking OneJev reveals URL and auto-start controls
        idx_oj = dlg.page._val_quant.findData("0.8b:Q8_0")
        assert idx_oj >= 0
        dlg.page._val_quant.setCurrentIndex(idx_oj)
        assert not dlg.page._val_url.isHidden()
        assert not dlg.page._val_autostart.isHidden()

        # Switching to Gemini hides server controls again
        idx_gem = dlg.page._val_quant.findData("gemini")
        dlg.page._val_quant.setCurrentIndex(idx_gem)
        assert dlg.page._val_url.isHidden()
        assert dlg.page._val_autostart.isHidden()

        # Switching back to QiroJudge and saving keeps backend == "qirojudge"
        dlg.page._val_quant.setCurrentIndex(0)
        assert dlg.page._val_url.isHidden()
        assert dlg.page._val_autostart.isHidden()
        dlg.page._save()
        reloaded = AppConfig.load(Path(tmp) / "config.json")
        assert reloaded.validation["backend"] == "qirojudge"
        dlg.close()


def test_i18n_visual_validation_translations():
    prev = i18n_core.language()
    try:
        i18n_core.load("es")
        assert i18n_core.tr("Visual validation") == "Validación visual"
        assert i18n_core.tr("Use visual validation") == "Usar validación visual"
        assert i18n_core.tr("Test QiroJudge") == "Probar QiroJudge"
        assert i18n_core.tr("Server URL:") == "URL del servidor:"
        i18n_core.load("en")
        assert i18n_core.tr("Visual validation") == "Visual validation"
    finally:
        i18n_core.load(prev)


def test_installer_demotes_onejev_and_defaults_to_qirojudge():
    app = QApplication.instance() or QApplication([])
    _ = app
    inst = _load_installer_module("installer")
    assert inst.DEFAULT_MODEL == ""
    assert inst.DEFAULT_MODEL_LAPTOP == ""

    wiz = inst.SetupWizard()
    wiz.hw.btns["cpu"].setChecked(True)
    wiz.comp.initializePage()

    # No OneJev checkbox should be checked by default
    assert wiz.comp.models() == []
    assert wiz.comp.default_model() == ""
    assert wiz.comp.onejev() == "none"
    opts = wiz.options()
    assert opts["models"] == []
    assert opts["default_model"] == ""

    # Plan must not schedule OneJev download/env/model steps by default
    worker = inst.Installer(opts)
    assert worker.models() == []
    task_keys = [k for k, _, _ in worker.plan()]
    assert "s_downloads" not in task_keys
    assert "s_oj_env" not in task_keys
    assert "s_oj_models" not in task_keys

    # Explicitly selecting OneJev schedules the optional steps
    wiz.comp.oj_btns["0.8b"].setChecked(True)
    assert "0.8b" in wiz.comp.models()
    opts_oj = wiz.options()
    worker_oj = inst.Installer(opts_oj)
    task_keys_oj = [k for k, _, _ in worker_oj.plan()]
    assert "s_oj_env" in task_keys_oj
    assert "s_oj_models" in task_keys_oj
    wiz.close()


def test_installer_v410_english_default(tmp_path):
    app = QApplication.instance() or QApplication([])
    _ = app
    inst = _load_installer_module("installer")
    assert inst.VERSION == "4.1.0"
    assert inst.LANG["code"] == "en"
    assert set(inst.MODEL_KEYS) == {"0.8b", "0.8b-q4", "4b-q8", "4b-q6", "custom"}
    assert set(inst.MODEL_FILES) == {"0.8b", "0.8b-q4", "4b-q8", "4b-q6"}
    assert set(inst.MODEL_NAMES) == {"0.8b", "0.8b-q4", "4b-q8", "4b-q6", "custom"}
    src = (ROOT / "tools" / "installer" / "installer.py").read_text(encoding="utf-8")
    assert "Uninstall QiroOCR.exe" in src
    assert 'f\'"{root / "Desinstalar QiroOCR.exe"}" --uninstall\'' not in src

    wiz = inst.SetupWizard()
    assert wiz.welcome.lang.itemData(0) == "en"
    assert wiz.welcome.lang.itemData(1) == "es"
    wiz.close()

    # Fresh installs create venv-lens matching setup_lens.bat; upgrades preserve venv-lens-new
    seen: list[str] = []
    worker = inst.Installer({"dir": str(tmp_path / "fresh")})
    worker._venv = lambda name: seen.append(name) or (tmp_path / name / "Scripts" / "python.exe")
    worker._pip = lambda *_a, **_kw: None
    worker.s_lens()
    assert seen == ["venv-lens"]

    legacy_dir = tmp_path / "upgrade"
    (legacy_dir / "venv-lens-new").mkdir(parents=True)
    seen.clear()
    worker_up = inst.Installer({"dir": str(legacy_dir)})
    worker_up._venv = lambda name: seen.append(name) or (legacy_dir / name / "Scripts" / "python.exe")
    worker_up._pip = lambda *_a, **_kw: None
    worker_up.s_lens()
    assert seen == ["venv-lens-new"]


def test_build_variants_onejev_optional_flag():
    src = (ROOT / "tools" / "installer" / "build_variants.py").read_text(encoding="utf-8")
    assert "--with-onejev" in src
    assert "qiro_judge_vision.onnx" in src


def test_motor_completo_engine_label_and_cli_alias(monkeypatch):
    app = QApplication.instance() or QApplication([])
    _ = app
    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig.load(Path(tmp) / "config.json")
        dlg = SettingsDialog(cfg)
        assert dlg.page._engine.itemText(0) == "Complete engine"
        assert dlg.page._engine.itemData(0) == "paddle"
        assert dlg.page._engine.itemData(1) == "fast"
        dlg.close()

    prev = i18n_core.language()
    try:
        i18n_core.load("es")
        assert i18n_core.tr("Complete engine") == "Motor completo"
        i18n_core.load("en")
        assert i18n_core.tr("Complete engine") == "Complete engine"
    finally:
        i18n_core.load(prev)

    from qiroocr import cli
    args_p = cli._build_parser().parse_args(["--video", "x.mp4", "--engine", "paddle"])
    args_c = cli._build_parser().parse_args(["--video", "x.mp4", "--engine", "completo"])
    assert args_p.engine == "paddle"
    assert args_c.engine == "completo"

    seen_engine = []
    monkeypatch.setattr(cli, "AppConfig", type("FakeCfg", (), {
        "load": staticmethod(lambda: AppConfig()),
    }))
    class FakeResult:
        subs = []
        reports = []
        lens_note = ""
        elapsed = 0.0
        phase_times = None
        info = type("I", (), {"fps": 25.0})()

        def total(self):
            return 0

    monkeypatch.setattr(cli, "run_extraction", lambda video, preset, cfg, progress, **kw: (
        seen_engine.append(cfg.globals.get("engine")),
        FakeResult(),
    )[1])
    monkeypatch.setattr(cli, "write_outputs", lambda *a, **kw: [])
    import qiroocr.workers as workers_mod
    monkeypatch.setattr(workers_mod, "ensure_signs_for_result", lambda *a, **kw: None)
    assert cli.run_cli(["--video", "x.mp4", "--zone", "0,0,10,10", "--engine", "completo"]) == 0
    assert seen_engine == ["paddle"]

    html = (ROOT / "src" / "qiroocr" / "web" / "static" / "index.html").read_text(encoding="utf-8")
    assert '<option value="paddle">Complete engine' in html


def test_validation_expected_languages_includes_spanish():
    app = QApplication.instance() or QApplication([])
    _ = app
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg = AppConfig.load(cfg_path)
        dlg = SettingsDialog(cfg)
        dlg.page._ensure_tab(2)

        items = {dlg.page._val_languages.itemData(i): dlg.page._val_languages.itemText(i)
                 for i in range(dlg.page._val_languages.count())}
        assert items["es"] == "Spanish"
        assert items["es_en"] == "Spanish or English"
        assert items["zh_en"] == "Chinese or English (automatic)"
        assert items["ch"] == "Chinese"
        assert items["en"] == "English"

        for code in ("es", "es_en"):
            dlg.page._val_languages.setCurrentIndex(dlg.page._val_languages.findData(code))
            dlg.page._save()
            reloaded = AppConfig.load(cfg_path)
            assert reloaded.validation["expected_languages"] == code
        dlg.close()

    prev = i18n_core.language()
    try:
        i18n_core.load("es")
        assert i18n_core.tr("Spanish") == "Español"
        assert i18n_core.tr("Spanish or English") == "Español o inglés"
    finally:
        i18n_core.load(prev)

