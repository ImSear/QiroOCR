"""Minimal OneJev + Lens window for selecting video, zone, range, and optional ASS reference."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from qiroocr.i18n import tr, trf

from .__main__ import _hms, _secs


class Worker(QObject):
    line = Signal(str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, opt, ref):
        super().__init__()
        self.opt, self.ref = opt, ref
        self.stop = threading.Event()

    def run(self):
        from .pipeline import run

        try:
            rep = run(self.opt, log=self.line.emit, is_cancelled=self.stop.is_set)
            if self.ref:
                from .evaluate import evaluate

                start = _hms(str(self.opt.t0)) if self.opt.t0 else None
                end = _hms(str(self.opt.t1)) if self.opt.t1 else None
                res = evaluate(rep["ass"], self.ref, start, end)
                Path(rep["report"]).with_suffix(".eval.json").write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                rep["evaluation"] = {k: v for k, v in res.items() if k != "details"}
            self.done.emit(rep)
        except KeyboardInterrupt:
            self.failed.emit(tr("Stopped."))
        except Exception as exc:  # Display the error to the user.
            import traceback

            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(tr("QiroOCR — Decision (OneJev) + Google Lens (experimental)"))
        self.resize(820, 640)
        self.video = QLineEdit()
        self.ref = QLineEdit()
        self.rect = [QSpinBox() for _ in range(4)]
        for box, val in zip(self.rect, (240, 690, 1440, 108)):
            box.setRange(0, 8000)
            box.setValue(val)
        self.start = QLineEdit()
        self.start.setPlaceholderText(tr("00:00:00 (empty = start)"))
        self.end = QLineEdit()
        self.end.setPlaceholderText(tr("empty = end"))
        self.auto = QCheckBox(tr("Detect zone automatically"))
        self.auto.setChecked(True)
        self.quant = QComboBox()
        from .pipeline import DECIDERS

        self.quant.addItems(list(DECIDERS))
        self.votes = QSpinBox()
        self.votes.setRange(1, 3)
        self.nocache = QCheckBox(tr("No cache (measure actual time)"))
        self.log = QPlainTextEdit(readOnly=True)
        self.go = QPushButton(tr("Extract"))
        self.halt = QPushButton(tr("Stop"), enabled=False)

        form = QFormLayout()
        form.addRow(
            tr("Video"), self._browse(self.video, tr("Video (*.mp4 *.mkv *.avi *.mov *.webm)"))
        )
        form.addRow(tr("Reference ASS (optional)"), self._browse(self.ref, tr("ASS (*.ass)")))
        rect = QHBoxLayout()
        for name, box in zip("XYWH", self.rect):
            rect.addWidget(QLabel(name))
            rect.addWidget(box)
        form.addRow(tr("Dialogue zone"), rect)
        form.addRow("", self.auto)
        form.addRow(tr("Start"), self.start)
        form.addRow(tr("End"), self.end)
        form.addRow(tr("Decision model"), self.quant)
        form.addRow(tr("Lens readings per line"), self.votes)
        form.addRow("", self.nocache)
        buttons = QHBoxLayout()
        buttons.addWidget(self.go)
        buttons.addWidget(self.halt)
        root = QVBoxLayout()
        root.addLayout(form)
        root.addLayout(buttons)
        root.addWidget(self.log)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)
        self.go.clicked.connect(self.start_run)
        self.halt.clicked.connect(lambda: self.worker and self.worker.stop.set())
        self.worker = self.thread = None

    def _browse(self, edit, filt):
        row = QHBoxLayout()
        row.addWidget(edit)
        b = QPushButton("…")
        b.clicked.connect(
            lambda: (p := QFileDialog.getOpenFileName(self, "", "", filt)[0])
            and edit.setText(p)
        )
        row.addWidget(b)
        return row

    def start_run(self):
        from .pipeline import Options

        if not Path(self.video.text()).exists():
            QMessageBox.warning(self, tr("Missing Video"), tr("Choose a video."))
            return
        rect = None if self.auto.isChecked() else tuple(b.value() for b in self.rect)
        opt = Options(
            self.video.text(),
            rect,
            _secs(self.start.text()) or 0.0,
            _secs(self.end.text()),
            decider=self.quant.currentText(),
            lens_votes=self.votes.value(),
            use_cache=not self.nocache.isChecked(),
        )
        self.log.clear()
        self.worker = Worker(opt, self.ref.text().strip() or None)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.line.connect(self.log.appendPlainText)
        self.worker.done.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.go.setEnabled(False)
        self.halt.setEnabled(True)
        self.thread.start()

    def _end(self):
        self.thread.quit()
        self.thread.wait()
        self.go.setEnabled(True)
        self.halt.setEnabled(False)

    def finished(self, rep):
        self._end()
        st = rep["stages"]
        self.log.appendPlainText(
            "\n"
            + tr("── Duration ──")
            + "\n"
            + "\n".join(f"{k}: {v:.1f}s" for k, v in st.items())
        )
        self.log.appendPlainText(
            trf(
                "{}: {} queries · Lens: {} readings",
                rep["decision_model"]["model"],
                rep["decision_model"]["calls"],
                rep["lens"]["calls"],
            )
        )
        ev = rep.get("evaluation")
        if ev:
            t = ev["timing"]
            self.log.appendPlainText(
                "\n"
                + tr("── Quality against reference ──")
                + "\n"
                + trf("Overall score: {:.2f}%", ev["overall_score_pct"])
                + "\n"
                + trf(
                    "Recall {:.1%} · Precision {:.1%} · Exact text {:.1%}",
                    ev["recall"],
                    ev["precision"],
                    ev["exact_text_rate"],
                )
                + "\n"
                + trf(
                    "Character accuracy {:.2%} · timing <=250 ms {:.1f}%",
                    ev["char_accuracy"],
                    t["both_within_250ms_pct"],
                )
            )
        self.log.appendPlainText(f"\nASS: {rep['ass']}\nReport: {rep['report']}")

    def failed(self, msg):
        self._end()
        self.log.appendPlainText("\n" + msg)


def main():
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    return app.exec()
