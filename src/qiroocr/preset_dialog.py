"""Create, duplicate, rename, delete, import, and export zone presets.

The dialog modifies the supplied ``AppConfig`` directly; the main window reloads
and saves it when the dialog closes.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qiroocr import ass_styles
from qiroocr.i18n import tr, trf
from qiroocr.models import Preset, StyleSpec, Zone
from qiroocr.theme import ensure_app_stylesheet


class PresetDialog(QDialog):
    def __init__(self, cfg, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle(tr("Crop presets"))
        ensure_app_stylesheet(self)
        self.setMinimumSize(520, 420)
        self._build()
        self._reload()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        title = QLabel(
            tr("One preset per series: save its zones, time ranges, and styles.")
        )
        title.setObjectName("Hint")
        title.setWordWrap(True)
        root.addWidget(title)

        body = QHBoxLayout()
        self._list = QListWidget()
        self._list.currentRowChanged.connect(self._on_row)
        self._list.itemDoubleClicked.connect(lambda _i: self._rename())
        body.addWidget(self._list, 1)

        side = QVBoxLayout()
        side.setSpacing(6)
        self._buttons: dict[str, QPushButton] = {}
        for key, text, slot in (
            ("new", tr("New"), self._new),
            ("dup", tr("Duplicate"), self._duplicate),
            ("ren", tr("Rename"), self._rename),
            ("del", tr("Delete"), self._delete),
            ("imp", tr("Import…"), self._import),
            ("exp", tr("Export…"), self._export),
            ("aeg", tr("Import from Aegisub"), self._import_aegisub),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            side.addWidget(b)
            self._buttons[key] = b
        side.addStretch()
        body.addLayout(side)
        root.addLayout(body, 1)

        self._detail = QLabel("")
        self._detail.setObjectName("Hint")
        self._detail.setWordWrap(True)
        self._detail.setMinimumHeight(52)
        self._detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        root.addWidget(self._detail)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(tr("Close"))
        buttons.rejected.connect(self.accept)
        root.addWidget(buttons)

    # ── List ─────────────────────────────────────────────────────────────────
    def _reload(self, select_id: str | None = None) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for preset in self.cfg.presets:
            item = QListWidgetItem(
                trf("{}   ({} zones)", preset.name, len(preset.zones))
            )
            item.setData(Qt.ItemDataRole.UserRole, preset.id)
            self._list.addItem(item)
        self._list.blockSignals(False)

        target = select_id or self.cfg.data.get("active_preset_id")
        for row in range(self._list.count()):
            if self._list.item(row).data(Qt.ItemDataRole.UserRole) == target:
                self._list.setCurrentRow(row)
                break
        else:
            if self._list.count():
                self._list.setCurrentRow(0)
        self._on_row(self._list.currentRow())

    def _current(self) -> Preset | None:
        item = self._list.currentItem()
        if item is None:
            return None
        return self.cfg.preset_by_id(item.data(Qt.ItemDataRole.UserRole))

    def _on_row(self, _row: int) -> None:
        preset = self._current()
        has = preset is not None
        for key in ("dup", "ren", "del", "exp"):
            self._buttons[key].setEnabled(has)
        if not has:
            self._detail.setText(tr('No presets. Create one with "New".'))
            return

        self.cfg.set_active_preset(preset.id)
        res = (
            f"{preset.video_width}×{preset.video_height}"
            if preset.video_width
            else tr("no reference resolution")
        )
        zones = (
            ", ".join(f"{z.name} ({z.w}×{z.h})" for z in preset.zones)
            or tr("no zones")
        )
        self._detail.setText(f"<b>{preset.name}</b> — {res}<br>{zones}")

    # ── Actions ──────────────────────────────────────────────────────────────
    def _new(self) -> None:
        name, ok = QInputDialog.getText(self, tr("New preset"), tr("Name:"))
        if not ok:
            return
        preset = self.cfg.add_preset(name.strip() or tr("New preset"))
        self.cfg.save()
        self._reload(preset.id)

    def _duplicate(self) -> None:
        preset = self._current()
        if preset is None:
            return
        clone = self.cfg.duplicate_preset(preset.id)
        self.cfg.save()
        if clone:
            self._reload(clone.id)

    def _rename(self) -> None:
        preset = self._current()
        if preset is None:
            return
        name, ok = QInputDialog.getText(
            self, tr("Rename preset"), tr("Name:"), text=preset.name
        )
        if not ok or not name.strip():
            return
        preset.name = name.strip()
        self.cfg.save()
        self._reload(preset.id)

    def _delete(self) -> None:
        preset = self._current()
        if preset is None:
            return
        answer = QMessageBox.question(
            self,
            tr("Delete preset"),
            trf(
                'Delete "{}" and its {} zones?\nThis cannot be undone.',
                preset.name,
                len(preset.zones),
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.cfg.delete_preset(preset.id)
        self.cfg.save()
        self._reload()

    def _export(self) -> None:
        preset = self._current()
        if preset is None:
            return
        default = f"{_safe(preset.name)}.preset.json"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Export preset"), default, tr("Preset (*.json)")
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(preset.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            QMessageBox.critical(
                self, tr("Export"), trf("Could not save:\n{}", exc)
            )

    def _import_aegisub(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("Import from Aegisub"),
            str(ass_styles.catalog_dir()),
            tr("Aegisub styles (*.ass *.sty)"),
        )
        if not path:
            return
        styles = ass_styles.read_catalog(Path(path))
        if not styles:
            QMessageBox.warning(
                self, tr("Import"), tr("The file contains no readable styles.")
            )
            return
        picker = QDialog(self)
        picker.setWindowTitle(tr("Choose styles"))
        picker.resize(520, 440)
        layout = QVBoxLayout(picker)
        layout.addWidget(QLabel(tr("Select styles: one zone will be created per style.")))
        listing = QListWidget()
        for style in styles:
            item = QListWidgetItem(f"{style.name} — {style.summary()}")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            listing.addItem(item)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Import"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(picker.accept)
        buttons.rejected.connect(picker.reject)
        layout.addWidget(buttons)
        if picker.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = [
            style
            for i, style in enumerate(styles)
            if listing.item(i).checkState() == Qt.CheckState.Checked
        ]
        if not chosen:
            QMessageBox.warning(self, tr("Import"), tr("Select at least one style."))
            return
        try:
            preset = preset_from_aegisub(Path(path), chosen)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(
                self, tr("Import"), trf("Could not read the file: {}", exc)
            )
            return
        preset.name = self.cfg.unique_preset_name(preset.name)
        self.cfg.presets.append(preset)
        self.cfg.set_active_preset(preset.id)
        self.cfg.save()
        self._reload(preset.id)

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Import preset"), "", tr("Preset (*.json);;All (*)")
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            preset = Preset.from_dict(data)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            QMessageBox.critical(
                self, tr("Import"), trf("Could not read the preset:\n{}", exc)
            )
            return
        if not preset.zones:
            QMessageBox.warning(self, tr("Import"), tr("The file contains no zones."))
            return
        # Use new IDs to avoid collisions with saved presets.
        preset = preset.copy_with_new_id(self.cfg.unique_preset_name(preset.name))
        self.cfg.presets.append(preset)
        self.cfg.set_active_preset(preset.id)
        self.cfg.save()
        self._reload(preset.id)

    def selected_id(self) -> str | None:
        preset = self._current()
        return preset.id if preset else None


def _safe(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in " -_").strip() or "preset"


def preset_from_aegisub(path: Path, styles: list[StyleSpec] | None = None) -> Preset:
    """Build a new preset; catalogs without a resolution use 1920×1080."""
    path = Path(path)
    chosen = ass_styles.read_catalog(path) if styles is None else styles
    if not chosen:
        raise ValueError("The file contains no readable styles.")
    width, height = 1920, 1080
    section = ""
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.lower()
        if section == "[script info]" and ":" in line:
            key, value = line.split(":", 1)
            try:
                number = int(value.strip())
            except ValueError:
                continue
            if 0 < number <= 100000:
                if key.strip().lower() == "playresx":
                    width = number
                elif key.strip().lower() == "playresy":
                    height = number
    preset = Preset(name=path.stem, video_width=width, video_height=height)
    for style in chosen:
        name = style.name.casefold()
        dialogue = any(
            word in name for word in ("default", "dialog", "main", "principal", "subtitulo")
        ) or (
            style.alignment == 2
            and not any(
                word in name
                for word in ("sign", "cartel", "title", "titulo", "song", "karaoke", "credit")
            )
        )
        preset.zones.append(
            Zone(
                name=style.name,
                x=round(width * 0.1),
                y=round(height * (0.85 if dialogue else 0.05)),
                w=max(1, round(width * 0.8)),
                h=max(1, round(height * 0.1)),
                color=preset.next_color(),
                style=StyleSpec.from_dict(style.to_dict()),
                style_auto=False,
            )
        )
    return preset
