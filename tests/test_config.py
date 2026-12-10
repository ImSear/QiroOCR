"""Configuration: v1->v2 migration, JSON roundtrip, and preset management."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qiroocr.config import AppConfig, migrate_v1
from qiroocr.models import Preset, StyleSpec, Zone

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  {'OK  ' if condition else 'FAIL'}  {label}")
    if not condition:
        FAILURES.append(label)
    if "pytest" in sys.modules:
        assert condition, label


def test_migration_v1() -> None:
    print("\n[v1 -> v2 migration]")
    old = {
        "frames_to_skip": 3,
        "conf_threshold": 80,
        "sim_threshold": 60,
        "save_srt_in_vid_dir": False,
        "output_dir": "D:/subs",
        "saved_crop_box": [156, 935, 1592, 125],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        path.write_text(json.dumps(old), encoding="utf-8")
        new = migrate_v1(old, path)

    check(new["version"] == 2, "marked as v2")
    check(new["global"]["frames_to_skip"] == 3, "frames_to_skip preserved")
    check(new["global"]["conf_threshold"] == 80, "conf_threshold preserved")
    check(new["global"]["sim_threshold"] == 60, "sim_threshold preserved")
    check(new["output"]["save_in_video_dir"] is False, "save_srt_in_vid_dir preserved")
    check(new["output"]["output_dir"] == "D:/subs", "output_dir preserved")

    presets = new["presets"]
    check(len(presets) == 1, "one preset created")
    zones = presets[0]["zones"]
    check(len(zones) == 1, "preset has one zone")
    check(zones[0]["rect"] == {"x": 156, "y": 935, "w": 1592, "h": 125},
          "saved crop box converted to zone")
    check(new["active_preset_id"] == presets[0]["id"], "preset set active")


def test_roundtrip() -> None:
    print("\n[JSON roundtrip]")
    cfg = AppConfig()
    preset = cfg.add_preset("Series A", 1920, 1080)
    preset.zones.append(Zone(name="Dialogues", x=10, y=900, w=1900, h=150,
                             style=StyleSpec(name="Dialogues", size=54)))
    z2 = Zone(name="Signs", x=10, y=40, w=1900, h=120, use_global_time=False,
              time_start="00:01:00", time_end="00:02:00",
              style=StyleSpec(name="Signs", alignment=8, italic=True))
    z2.lang = "en"
    preset.zones.append(z2)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        cfg.save(path)
        again = AppConfig.load(path)

    check(json.dumps(cfg.to_dict(), sort_keys=True) ==
          json.dumps(again.to_dict(), sort_keys=True), "contents survive intact")
    reloaded = again.active_preset()
    check(reloaded is not None and len(reloaded.zones) == 2, "both zones restored")
    check(reloaded.zones[1].lang == "en", "zone language preserved")
    check(reloaded.zones[1].use_global_time is False, "zone time range preserved")
    check(reloaded.zones[1].style.alignment == 8, "style alignment preserved")


def test_inheritance() -> None:
    print("\n[zone -> global settings inheritance]")
    globals_cfg = {"time_start": "00:00:10", "time_end": "00:05:00",
                   "lang": "ch", "conf_threshold": 75, "sim_threshold": 65}
    zone = Zone(name="Z", x=0, y=0, w=100, h=50)
    check(zone.effective_times(globals_cfg) == ("00:00:10", "00:05:00"),
          "inherits global times when unset")
    check(zone.effective("lang", globals_cfg) == "ch", "inherits global language when unset")
    check(zone.effective("conf_threshold", globals_cfg) == 75, "inherits global confidence")

    zone.use_global_time = False
    zone.time_start, zone.time_end = "00:02:00", "00:03:00"
    zone.lang = "japan"
    zone.conf_threshold = 90
    check(zone.effective_times(globals_cfg) == ("00:02:00", "00:03:00"),
          "zone time overrides global")
    check(zone.effective("lang", globals_cfg) == "japan", "zone language overrides global")
    check(zone.effective("conf_threshold", globals_cfg) == 90, "zone confidence overrides global")


def test_presets() -> None:
    print("\n[preset management]")
    cfg = AppConfig()
    a = cfg.add_preset("Series")
    a.zones.append(Zone(name="Z", x=0, y=0, w=10, h=10))
    b = cfg.add_preset("Series")           # duplicate name
    check(b.name == "Series 2", "duplicate names get numbered")

    clone = cfg.duplicate_preset(a.id)
    check(clone is not None and clone.id != a.id, "duplicate gets its own id")
    check(clone.zones[0].id != a.zones[0].id, "duplicated zones get new ids")
    check(cfg.data["active_preset_id"] == clone.id, "duplicate becomes active")

    cfg.delete_preset(clone.id)
    check(cfg.preset_by_id(clone.id) is None, "preset removed")
    check(cfg.active_preset() is not None, "fallback active preset remains")


def test_style_name_follows_zone() -> None:
    print("\n[style name follows zone name]")
    zone = Zone(name="Dialogue", x=0, y=0, w=10, h=10,
                style=StyleSpec(name="Dialogue"))
    check(zone.style_auto, "new zone starts with auto style name")

    zone.rename("Dialogues")
    check(zone.name == "Dialogues", "zone renamed")
    check(zone.style.ass_name() == "Dialogues",
          f"and style follows it: {zone.style.ass_name()}")

    zone.rename("Dialogues-UP")
    check(zone.style.ass_name() == "Dialogues-UP", "follows subsequent renames too")

    # Setting a custom style name detaches it from zone renames.
    zone.style.name = "karaoke-furigana"
    zone.mark_style_custom()
    check(zone.style_auto is False, "custom style name disables auto sync")
    zone.rename("Other name")
    check(zone.style.ass_name() == "karaoke-furigana",
          "zone rename leaves custom style name untouched")

    # Setting style back to the derived zone name re-enables sync.
    zone.style.name = "Othername"
    zone.mark_style_custom()
    check(zone.style_auto is True, "matching derived name re-enables sync")

    # Zone created as "Zone" and renamed afterwards.
    z2 = Zone(name="Zone", x=0, y=0, w=10, h=10, style=StyleSpec(name="Zone"))
    z2.rename("Dialogues-UP")
    check(z2.style.ass_name() == "Dialogues-UP",
          "zone created as Zone ends up with style Dialogues-UP")

    # sync_style_name() updates zones saved before auto-sync tracking existed.
    legacy = Zone.from_dict({"name": "Dialogues", "rect": {"x": 0, "y": 0, "w": 5, "h": 5},
                             "style": {"name": "Dialogo"}})
    check(legacy.style_auto, "legacy config treated as auto")
    check(legacy.sync_style_name() is True, "detects sync needed")
    check(legacy.style.ass_name() == "Dialogues", "updates style to zone name")
    check(legacy.sync_style_name() is False, "second pass is a no-op")

    # Style names are sanitized for ASS (no commas).
    z3 = Zone(name="Top, center", x=0, y=0, w=5, h=5)
    z3.rename("Top, center")
    check("," not in z3.style.ass_name(),
          f"style name omits commas: {z3.style.ass_name()}")


def test_scaling() -> None:
    print("\n[resolution scaling]")
    preset = Preset(name="1080p", video_width=1920, video_height=1080,
                    zones=[Zone(name="Z", x=156, y=935, w=1592, h=125)])
    preset.scaled_to(3840, 2160)
    z = preset.zones[0]
    check((z.x, z.y, z.w, z.h) == (312, 1870, 3184, 250), "zone doubles in 4K")
    check((preset.video_width, preset.video_height) == (3840, 2160),
          "reference resolution updated")


def test_validation_and_signs_defaults() -> None:
    print("\n[validation and signs defaults]")
    cfg = AppConfig()
    check(cfg.validation.get("backend") == "qirojudge", "validation.backend defaults to qirojudge")
    check(cfg.validation.get("enabled") is True, "validation.enabled defaults to True")
    check(cfg.signs.get("enabled") is False, "signs.enabled defaults to False")
    check(cfg.signs.get("time_mode") == "global", "signs.time_mode defaults to global")
    check(cfg.signs.get("time_start") == "", "signs.time_start defaults to empty")
    check(cfg.signs.get("time_end") == "", "signs.time_end defaults to empty")
    check(cfg.signs.get("fast_scan") is True, "signs.fast_scan backward-compatible")

    cfg.signs["enabled"] = True
    cfg.signs["time_mode"] = "custom"
    cfg.signs["time_start"] = "00:01:15"
    cfg.signs["time_end"] = "00:03:45"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        cfg.save(path)
        again = AppConfig.load(path)
    check(again.signs["time_mode"] == "custom", "signs.time_mode survives save")
    check(again.signs["time_start"] == "00:01:15", "signs.time_start survives save")
    check(again.signs["time_end"] == "00:03:45", "signs.time_end survives save")


if __name__ == "__main__":
    test_migration_v1()
    test_roundtrip()
    test_inheritance()
    test_presets()
    test_style_name_follows_zone()
    test_scaling()
    test_validation_and_signs_defaults()
    print("\n" + ("TODO OK" if not FAILURES else f"{len(FAILURES)} FALLOS: {FAILURES}"))
    sys.exit(1 if FAILURES else 0)
