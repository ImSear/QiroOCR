"""Save extraction checkpoints as readable JSON in ``sessions/*.json``.

OCR checkpoints include the latest processed frame and extracted lines. Optional
asynchronous writes keep only the latest pending checkpoint; ``flush()`` waits for
it before a synchronous save. Phase boundaries and manual edits can also be saved.
Unfinished sessions can be recovered, and interrupted OCR can resume from its
last frame. Writes use a temporary file and atomic replacement.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import posixpath
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from qiroocr.config import APP_ROOT
from qiroocr.models import ExtractedSub, Preset, ZoneReport

SESSIONS_DIR = APP_ROOT / "sessions"
FORMAT_VERSION = 2


def normalize_legacy(data):
    """Copy session data and migrate legacy Spanish machine values, keeping user text.

    Maps v3.x and v4.0.0 internal removal reasons, flags, and review reasons to
    canonical English keys while leaving OCR text, zone names, and hashes intact.
    """
    removals = {
        "residuo": "fade_residue",
        "destello_sin_texto": "textless_flash",
        "agrupada": "grouped",
        "idioma": "language",
        "creditos": "credits",
        "duplicado verificado": "verified_duplicate",
        "duplicado_verificado": "verified_duplicate",
        "revision_idioma": "language_review",
        "sin_texto_visual": "no_visible_text",
        "revision_visual": "visual_review",
        "fuera_de_estilo": "out_of_style",
        "texto_de_escena": "scene_text",
    }
    flags = {
        "idioma": "Language mismatch",
        "créditos": "credits",
        "posible duplicado": "Possible duplicate",
        "validación visual pendiente": "visual validation pending",
        "límites temporales a revisar": "timing boundaries to review",
        "repetición anómala de caracteres": "abnormal character repetition",
        "Unión comprobada con Paddle frame a frame y revisión visual del video":
            "Merge checked with Paddle frame by frame and visual review of the video",
        "Créditos finales (racha de líneas cortas con cargos y nombres)":
            "End credits (run of short lines with roles and names)",
        "Fragmentos unidos tras comprobar los frames intermedios":
            "Fragments merged after checking intermediate frames",
        "Descartada: destello fuera de la línea base de subtítulos; restaurable":
            "Discarded: flash outside subtitle baseline; restorable",
        "Apartada del archivo: símbolo o letra suelta sin respaldo visual; restaurable":
            "Set aside from output: isolated symbol or character without visual support; restorable",
        "Descartada: OneJev no ve texto en varios frames":
            "Discarded: no text visible across multiple frames",
        "Descartada: no se ve texto en varios frames":
            "Discarded: no text visible across multiple frames",
        "Descartada: destello de símbolo o dígito suelto; restaurable":
            "Discarded: isolated symbol or digit flash; restorable",
        "Descartada: destello de 1-2 frames sin texto visible; restaurable":
            "Discarded: 1-2 frame flash without visible text; restorable",
        "Descartada: logo o aviso promocional; restaurable":
            "Discarded: logo or promotional notice; restorable",
        "Descartada: sin lectura ni presencia de diálogo; restaurable":
            "Discarded: no reading or dialogue presence; restorable",
        "Descartada: rótulo o ruido visual sin presencia suficiente de diálogo; restaurable":
            "Discarded: sign or visual noise without sufficient dialogue presence; restorable",
        "Descartada: destello de cartel fuera de la línea base; restaurable":
            "Discarded: sign flash outside baseline; restorable",
        "Propuesta de Lens pendiente de validación visual":
            "Lens proposal pending visual validation",
        "Zona de validación no disponible":
            "Validation zone unavailable",
        "Evento demasiado breve para confirmar por consenso":
            "Event too brief to confirm by consensus",
        "validación Gemini no disponible (fallback Paddle)":
            "Gemini validation unavailable (Paddle fallback)",
        "más de seis candidatos: comparación parcial":
            "more than six candidates: partial comparison",
    }
    review_reasons = {
        "fragmento_o_ruido_visual": "fragment_or_visual_noise",
        "columnas_de_creditos_mezcladas": "mixed_credit_columns",
    }

    def flag_part(flag: str) -> str:
        flag = flags.get(flag, flag)
        prefix, suffix = "Resto de «", "» al aparecer o desvanecerse"
        if flag.startswith(prefix) and flag.endswith(suffix):
            return 'Remnant of "{}" as it appears or fades'.format(
                flag[len(prefix) : -len(suffix)]
            )
        prefix = "Descartada tras revisión visual: "
        if flag.startswith(prefix):
            reason = flag[len(prefix) :]
            return "Discarded after visual review: " + review_reasons.get(reason, reason)
        prefix = "Gemini propone: "
        if flag.startswith(prefix):
            return "Gemini proposes: " + flag[len(prefix) :]
        return flag

    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: visit(item) for key, item in value.items()}
        reason = result.get("removed_by")
        if isinstance(reason, str):
            result["removed_by"] = removals.get(reason, reason)
        review = result.get("manual_review")
        if isinstance(review, dict) and isinstance(review.get("reason"), str):
            review["reason"] = review_reasons.get(review["reason"], review["reason"])
        flag = result.get("flagged")
        if isinstance(flag, str):
            whole = flag_part(flag)
            result["flagged"] = (
                whole
                if whole != flag
                else "; ".join(flag_part(part) for part in flag.split("; "))
            )
        return result

    return visit(data)


def display_flag(flag: str) -> str:
    """Normalize legacy reasons and translate each compound component."""
    from qiroocr.i18n import tr

    normalized = normalize_legacy({"flagged": flag or ""})["flagged"]
    if normalized.startswith(('Remnant of "', "Discarded after visual review: ", "Gemini proposes: ")):
        return tr(normalized)
    return "; ".join(tr(part) for part in normalized.split("; "))


# Per-file locks prevent concurrent writes to the same temporary file; tickets
# prevent an older checkpoint from overwriting a newer committed one.
_write_guard = threading.Lock()
_path_locks: dict[str, threading.Lock] = {}
_tickets: dict[str, int] = {}
_committed: dict[str, int] = {}


def _path_key(path: Path) -> str:
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except OSError:
        return os.path.normcase(str(path))


def _path_lock(path: Path) -> threading.Lock:
    key = _path_key(path)
    with _write_guard:
        lock = _path_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _path_locks[key] = lock
        return lock


def _claim(path: Path) -> int:
    key = _path_key(path)
    with _write_guard:
        ticket = _tickets.get(key, 0) + 1
        _tickets[key] = ticket
        return ticket


def _commit(path: Path, ticket: int, payload: dict) -> bool:
    """Write JSON unless a newer checkpoint has already been committed."""
    key = _path_key(path)
    with _path_lock(path):
        with _write_guard:
            if ticket < _committed.get(key, 0):
                return False
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        tmp.replace(target)
        with _write_guard:
            _committed[key] = max(_committed.get(key, 0), ticket)
        return True


# Phases in execution order; the saved phase records progress.
PHASE_OCR = "ocr"
PHASE_MERGED = "merged"
PHASE_TEMPORAL = "temporal"
PHASE_VALIDATING = "validating"
PHASE_VALIDATED = "validated"
PHASE_LENS = "lens"
PHASE_CLEANUP = "cleanup"
PHASE_GROUPED = "grouped"
PHASE_DONE = "done"

_PHASE_LABEL = {
    PHASE_OCR: "Incomplete OCR",
    PHASE_MERGED: "OCR complete",
    PHASE_TEMPORAL: "boundary review pending",
    PHASE_VALIDATING: "visual validation pending",
    PHASE_VALIDATED: "visual validation complete",
    PHASE_LENS: "Lens review complete",
    PHASE_CLEANUP: "language cleanup complete",
    PHASE_GROUPED: "grouping complete",
    PHASE_DONE: "complete",
}


@dataclass
class Session:
    """State needed to restore the window to its previous state."""

    video_path: str = ""
    preset_id: str = ""
    preset_name: str = ""
    preset: dict = field(default_factory=dict)      # copy in case the preset no longer exists
    fps: float = 0.0
    width: int = 0
    height: int = 0
    num_frames: int = 0
    by_zone: dict[str, list[ExtractedSub]] = field(default_factory=dict)
    reports: list[ZoneReport] = field(default_factory=list)
    phase: str = PHASE_OCR
    completed_phases: list = field(default_factory=list)
    # OCR progress for resuming.
    last_frame: int = -1        # last processed frame (-1 = none)
    first_frame: int = 0        # starting frame
    total_frames: int = 0       # number of steps in the full pass
    elapsed: float = 0.0
    lens_note: str = ""
    processing_identity: str = ""
    validation_identity: str = ""
    saved_at: float = 0.0
    path: Path | None = None

    # ── State ────────────────────────────────────────────────────────────────
    def total_subs(self) -> int:
        return sum(len(v) for v in self.by_zone.values())

    def is_finished(self) -> bool:
        return self.phase == PHASE_DONE

    def can_resume(self) -> bool:
        """Return whether extraction can resume from this checkpoint."""
        if self.phase in (
            PHASE_MERGED,
            PHASE_TEMPORAL,
            PHASE_VALIDATING,
            PHASE_VALIDATED,
            PHASE_LENS,
            PHASE_CLEANUP,
            PHASE_GROUPED,
        ):
            return bool(self.by_zone)
        return (
            self.phase == PHASE_OCR
            and self.last_frame >= 0
            and self.last_frame < self.num_frames - 1
        )

    def progress_pct(self) -> int:
        if self.phase != PHASE_OCR or self.total_frames <= 0:
            return 100
        done = max(0, self.last_frame - self.first_frame)
        return max(0, min(99, int(done / self.total_frames * 100)))

    def phase_label(self) -> str:
        from qiroocr.i18n import tr

        return tr(_PHASE_LABEL.get(self.phase, self.phase))

    def describe(self) -> str:
        """Return a line for the recovery dialog."""
        from qiroocr.i18n import trf

        when = time.strftime("%d/%m %H:%M", time.localtime(self.saved_at or time.time()))
        bits = [trf("{} lines", self.total_subs()), self.phase_label()]
        if self.phase == PHASE_OCR:
            bits.append(f"{self.progress_pct()} %")
        return f"{Path(self.video_path).name} · {' · '.join(bits)} · {when}"

    # ── Persistence ──────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {
            "format": FORMAT_VERSION,
            "video_path": self.video_path,
            "preset_id": self.preset_id,
            "preset_name": self.preset_name,
            "preset": self.preset,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "num_frames": self.num_frames,
            "phase": self.phase,
            "completed_phases": self.completed_phases,
            "last_frame": self.last_frame,
            "first_frame": self.first_frame,
            "total_frames": self.total_frames,
            "elapsed": self.elapsed,
            "lens_note": self.lens_note,
            "processing_identity": self.processing_identity,
            "validation_identity": self.validation_identity,
            "saved_at": self.saved_at or time.time(),
            "by_zone": {
                zid: [s.to_dict() for s in subs] for zid, subs in self.by_zone.items()
            },
            "reports": [r.to_dict() for r in self.reports],
        }

    @classmethod
    def from_dict(cls, data: dict, path: Path | None = None) -> "Session":
        data = normalize_legacy(data)
        session = cls(
            video_path=str(data.get("video_path", "")),
            preset_id=str(data.get("preset_id", "")),
            preset_name=str(data.get("preset_name", "")),
            preset=data.get("preset") or {},
            fps=float(data.get("fps", 0.0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            num_frames=int(data.get("num_frames", 0)),
            phase=str(data.get("phase", PHASE_OCR)),
            completed_phases=list(data.get("completed_phases", [])),
            last_frame=int(data.get("last_frame", -1)),
            first_frame=int(data.get("first_frame", 0)),
            total_frames=int(data.get("total_frames", 0)),
            elapsed=float(data.get("elapsed", 0.0)),
            lens_note=str(data.get("lens_note", "")),
            processing_identity=str(data.get("processing_identity", "")),
            validation_identity=str(data.get("validation_identity", "")),
            saved_at=float(data.get("saved_at", 0.0)),
        )
        session.by_zone = {
            str(zid): [ExtractedSub.from_dict(d) for d in (subs or [])]
            for zid, subs in (data.get("by_zone") or {}).items()
        }
        session.reports = [ZoneReport.from_dict(d) for d in (data.get("reports") or [])]
        if "completed_phases" not in data and session.phase not in (
            PHASE_OCR,
            PHASE_TEMPORAL,
            PHASE_VALIDATING,
            PHASE_DONE,
        ):
            session.completed_phases = [PHASE_MERGED, session.phase]
        session.path = path
        return session

    def save(self, path: Path | None = None) -> Path | None:
        """Write atomically; report filesystem errors without stopping extraction."""
        target = Path(path) if path else (self.path or path_for(self.video_path, self.preset_id))
        self.saved_at = time.time()
        self.path = target
        try:
            payload = self.to_dict()
            _commit(target, _claim(target), payload)
            return target
        except OSError as exc:
            print(f"Could not save the session: {exc}")
            return None

    def delete(self) -> None:
        if self.path is not None:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


# ── Files ────────────────────────────────────────────────────────────────────
def path_for(video_path: str, preset_id: str = "", directory: Path | None = None) -> Path:
    """Use one file per video and preset; re-extraction replaces the session."""
    folder = Path(directory) if directory else SESSIONS_DIR
    raw = str(video_path)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", raw):
        clean_raw = raw.replace("\\", "/")
        norm_path = posixpath.normpath(clean_raw).lower()
        stem = _safe_stem(Path(clean_raw).stem.lower()) or "session"
    else:
        norm_path = Path(raw).resolve().as_posix().lower()
        stem = _safe_stem(Path(raw).stem) or "session"
    key = f"{norm_path}|{preset_id}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return folder / f"{stem}_{digest}.json"


def load(path: Path) -> Session | None:
    try:
        with Path(path).open(encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return Session.from_dict(data, Path(path))


def list_sessions(directory: Path | None = None) -> list[Session]:
    """Return saved sessions from newest to oldest."""
    folder = Path(directory) if directory else SESSIONS_DIR
    found: list[Session] = []
    try:
        files = list(folder.glob("*.json"))
    except OSError:
        return []
    for file in files:
        session = load(file)
        if session is not None:
            found.append(session)
    found.sort(key=lambda s: s.saved_at, reverse=True)
    return found


def find_for(
    video_path: str, preset_id: str = "", directory: Path | None = None
) -> Session | None:
    """Return the session for this video and preset, if it exists."""
    return load(path_for(video_path, preset_id, directory))


def prune(keep: int = 10, directory: Path | None = None) -> int:
    """Keep the ``keep`` most recent sessions and return the number removed."""
    sessions = list_sessions(directory)
    removed = 0
    for session in sessions[max(0, keep) :]:
        session.delete()
        removed += 1
    return removed


def _safe_stem(name: str) -> str:
    cleaned = "".join(c for c in name if c.isalnum() or c in " -_.").strip()
    return cleaned[:60].rstrip(". ")


class SessionSaver:
    """Bridge extraction and disk persistence.

    The runner calls ``on_ocr`` during video processing and ``on_phase`` at
    phase boundaries. Passing ``None`` to the runner disables saving.
    """

    def __init__(self, video_path: str, preset, cfg, session: Session | None = None) -> None:
        self.cfg = cfg
        self.session = session or Session()
        identity = processing_identity(video_path, preset, cfg)
        if (
            session
            and session.can_resume()
            and session.processing_identity
            and identity != session.processing_identity
        ):
            raise ValueError(
                "The video or OCR settings have changed since the checkpoint; "
                "start a new extraction or restore the previous settings."
            )
        self.session.processing_identity = identity
        identity_settings = dict(cfg.validation)
        if not identity_settings.get("selective", False):
            for key in (
                "selective",
                "selective_mode",
                "selective_flash_conf",
                "selective_conf",
                "selective_min_frames",
                "selective_min_chars",
            ):
                identity_settings.pop(key, None)
        validation_key = hashlib.sha256(
            json.dumps(identity_settings, sort_keys=True).encode()
        ).hexdigest()
        if session and session.validation_identity and session.validation_identity != validation_key:
            session.completed_phases = [
                p for p in session.completed_phases if p != PHASE_VALIDATED
            ]
            if session.phase in (PHASE_VALIDATED, PHASE_LENS, PHASE_CLEANUP, PHASE_GROUPED):
                session.phase = PHASE_VALIDATING
        self.session.validation_identity = validation_key
        self.session.video_path = video_path
        self.session.preset_id = getattr(preset, "id", "")
        self.session.preset_name = getattr(preset, "name", "")
        self.session.preset = preset.to_dict() if hasattr(preset, "to_dict") else {}
        if self.session.path is None:
            self.session.path = path_for(video_path, self.session.preset_id)
        self.enabled = bool(cfg.output.get("autosave_session", True))
        self.interval = float(cfg.output.get("autosave_interval_s", 20) or 20)
        self.write_files = bool(cfg.output.get("autosave_files", False))
        self.async_ocr = bool(cfg.output.get("speed_async_session", False))
        self._started = time.time()
        self._lock = threading.Lock()
        self._latest: tuple | None = None
        self._thread: threading.Thread | None = None

    # ── During OCR ───────────────────────────────────────────────────────────
    def on_ocr(self, by_zone: dict, last_frame: int, first_frame: int, total: int) -> None:
        if not self.enabled:
            return
        s = self.session
        s.by_zone = by_zone
        s.phase = PHASE_OCR
        s.last_frame = last_frame
        s.first_frame = first_frame
        s.total_frames = total
        s.elapsed = time.time() - self._started
        if not self.async_ocr:
            s.save()
            return
        s.saved_at = time.time()
        if s.path is None:
            s.path = path_for(s.video_path, s.preset_id)
        # Detach the snapshot: OCR continues mutating subtitles, and to_dict()
        # shares their internal dicts.
        self._enqueue(s.path, copy.deepcopy(s.to_dict()))

    def _enqueue(self, path: Path, payload: dict) -> None:
        ticket = _claim(path)
        with self._lock:
            self._latest = (path, ticket, payload)
            thread = self._thread
            if thread is not None and thread.is_alive():
                return
            self._thread = threading.Thread(target=self._drain, name="qiro-session", daemon=True)
            self._thread.start()

    def _drain(self) -> None:
        while True:
            with self._lock:
                item = self._latest
                self._latest = None
                if item is None:
                    self._thread = None
                    return
            path, ticket, payload = item
            try:
                _commit(path, ticket, payload)
            except OSError as exc:
                print(f"Could not save the session: {exc}")

    def flush(self) -> None:
        """Wait for the latest OCR checkpoint to reach disk."""
        while True:
            with self._lock:
                thread = self._thread
                alive = (
                    thread is not None
                    and thread.is_alive()
                    and thread is not threading.current_thread()
                )
            if alive:
                thread.join()
                continue
            with self._lock:
                if self._thread is not None and self._thread.is_alive():
                    continue
                item = self._latest
                self._latest = None
            if item is None:
                return
            path, ticket, payload = item
            try:
                _commit(path, ticket, payload)
            except OSError as exc:
                print(f"Could not save the session: {exc}")
            return

    # ── At phase boundaries ──────────────────────────────────────────────────
    def on_phase(self, phase: str, info, by_zone: dict, note: str = "") -> None:
        if not self.enabled:
            return
        self.flush()
        s = self.session
        s.by_zone = by_zone
        s.phase = phase
        closed = phase in (
            PHASE_MERGED,
            PHASE_VALIDATED,
            PHASE_LENS,
            PHASE_CLEANUP,
            PHASE_GROUPED,
        )
        if phase == PHASE_VALIDATED:
            from qiroocr.validation.runner import validation_targets

            if any(
                x.validation_status in ("pending", "failed")
                for x in validation_targets(by_zone, self.cfg.validation)
            ):
                closed = False
        if closed and phase not in s.completed_phases:
            s.completed_phases.append(phase)
        s.fps, s.width, s.height = info.fps, info.width, info.height
        s.num_frames = info.num_frames
        s.elapsed = time.time() - self._started
        if note:
            s.lens_note = note
        # After OCR, remaining phases operate on in-memory results.
        if phase != PHASE_OCR:
            s.last_frame = -1
        s.save()

    def finish(self, result) -> None:
        """Save the completed extraction or its pending validation state."""
        if not self.enabled:
            return
        self.flush()
        s = self.session
        s.by_zone = result.by_zone
        s.reports = list(result.reports)
        from qiroocr.validation.runner import validation_targets

        remaining = self.cfg.validation.get("enabled", True) and any(
            x.validation_status in ("pending", "failed")
            for x in validation_targets(result.by_zone, self.cfg.validation)
        )
        s.phase = PHASE_VALIDATING if remaining else PHASE_DONE
        s.last_frame = -1
        s.elapsed = result.elapsed
        s.lens_note = result.lens_note
        s.save()
        if s.path and s.path.parent == SESSIONS_DIR:
            prune(int(self.cfg.output.get("keep_sessions", 10) or 10))

    def resume_point(self) -> tuple[int, dict | None]:
        """Return the resume frame and previously extracted lines."""
        if self.session.phase == PHASE_OCR and self.session.can_resume():
            return self.session.last_frame, self.session.by_zone
        return -1, None


def processing_identity(video_path, preset, cfg):
    video = Path(video_path)
    try:
        stat = video.stat()
        file_key = [str(video.resolve()), stat.st_size, stat.st_mtime_ns]
    except OSError:
        file_key = [str(video.resolve())]
    zones = [
        {k: v for k, v in z.to_dict().items() if k not in ("style", "style_auto", "name", "color")}
        for z in getattr(preset, "zones", [])
    ]
    payload = [file_key, zones, cfg.globals, cfg.signs]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
