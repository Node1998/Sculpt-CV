"""Main application window: toolbar, viewport, timeline, export dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal, QObject
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSlider, QToolBar, QVBoxLayout,
    QWidget,
)

from ..core.engine import MaskEngine
from ..core.strokes import BrushMode, BrushStroke
from .viewport import Viewport


class _JobSignals(QObject):
    """Marshals worker-thread callbacks onto the Qt main thread."""
    frame_ready = Signal(int)
    progress = Signal(int)


class MainWindow(QMainWindow):
    def __init__(self, checkpoint: str | None = None):
        super().__init__()
        self.setWindowTitle("MaskForge")
        self.engine = MaskEngine(checkpoint)
        self.current_frame = 0
        self.current_object = 1
        self._signals = _JobSignals()
        self._signals.frame_ready.connect(self._on_async_frame)

        self.viewport = Viewport()
        self.viewport.stroke_finished.connect(self._on_stroke)

        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setEnabled(False)
        self.timeline.valueChanged.connect(self._on_seek)
        self.frame_label = QLabel("no video")

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addWidget(self.viewport, stretch=1)
        row = QHBoxLayout()
        row.addWidget(self.timeline, stretch=1)
        row.addWidget(self.frame_label)
        lay.addLayout(row)
        self.setCentralWidget(central)

        self._build_toolbar()
        self._build_menu()
        self.statusBar().showMessage(
            f"Backend: {self.engine.backend.name}"
            + ("" if self.engine.backend.name == "sam2"
               else "  (GrabCut fallback — run scripts/download_models.py for SAM 2)"))

    # ------------------------------- chrome ------------------------------ #
    def _build_toolbar(self):
        tb = QToolBar("Brushes")
        self.addToolBar(tb)

        self.mode_box = QComboBox()
        self.mode_box.addItem("Magic Brush (+)", BrushMode.MAGIC_ADD)
        self.mode_box.addItem("Magic Brush (−)", BrushMode.MAGIC_SUBTRACT)
        self.mode_box.addItem("Edge Eraser", BrushMode.ERASER)
        self.mode_box.currentIndexChanged.connect(
            lambda _: setattr(self.viewport, "brush_mode",
                              self.mode_box.currentData()))
        tb.addWidget(QLabel(" Brush: "))
        tb.addWidget(self.mode_box)

        def spin(label, lo, hi, val, step=1.0):
            tb.addWidget(QLabel(f"  {label}: "))
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setSingleStep(step)
            tb.addWidget(s)
            return s

        self.size_spin = spin("Size", 2, 500, 40)
        self.size_spin.valueChanged.connect(
            lambda v: setattr(self.viewport, "brush_size_px", v))
        self.hardness_spin = spin("Hardness", 0.0, 1.0, 0.8, 0.05)
        self.feather_spin = spin("Feather", 0.0, 50.0, 4.0)

        tb.addSeparator()
        btn_prop = QPushButton("Propagate ▶◀")
        btn_prop.clicked.connect(self._on_propagate)
        tb.addWidget(btn_prop)
        btn_refine = QPushButton("Refine Edges")
        btn_refine.clicked.connect(self._on_refine)
        tb.addWidget(btn_refine)

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        open_act = QAction("&Open Video…", self, shortcut=QKeySequence.Open,
                           triggered=self._on_open)
        export_act = QAction("&Export…", self, shortcut="Ctrl+E",
                             triggered=self._on_export)
        m.addActions([open_act, export_act])
        e = self.menuBar().addMenu("&Edit")
        undo = QAction("Undo", self, shortcut=QKeySequence.Undo,
                       triggered=self._on_undo)
        redo = QAction("Redo", self, shortcut=QKeySequence.Redo,
                       triggered=self._on_redo)
        e.addActions([undo, redo])

    # ------------------------------ handlers ----------------------------- #
    def _on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open video", "", "Video files (*.mp4 *.mov *.avi *.mkv *.webm)")
        if not path:
            return
        info = self.engine.load_video(path)
        self.timeline.setEnabled(True)
        self.timeline.setRange(0, info.num_frames - 1)
        self.timeline.setValue(0)
        self._show_frame(0)

    def _show_frame(self, idx: int):
        self.current_frame = idx
        frame = self.engine.video.frame(idx)
        alpha = self.engine.doc.composite_alpha_all(idx)
        flag = (" ⚠ low confidence"
                if idx in self.engine.low_confidence_frames.get(self.current_object, set())
                else "")
        self.viewport.set_frame(frame, alpha)
        self.frame_label.setText(
            f"{idx + 1}/{self.engine.video.info.num_frames}{flag}")

    def _on_seek(self, idx: int):
        if self.engine.video is not None:
            self._show_frame(idx)

    def _on_stroke(self, points: list, mode: BrushMode):
        if self.engine.video is None:
            return
        stroke = BrushStroke(
            frame_idx=self.current_frame, points=points, mode=mode,
            object_id=self.current_object,
            size_px=self.size_spin.value(),
            hardness=self.hardness_spin.value(),
            feather_px=self.feather_spin.value())
        alpha = self.engine.apply_stroke(stroke)
        self.viewport.set_alpha(alpha)

    def _on_undo(self):
        if self.engine.video is not None:
            self.viewport.set_alpha(self.engine.undo(self.current_frame))

    def _on_redo(self):
        if self.engine.video is not None:
            self.viewport.set_alpha(self.engine.redo(self.current_frame))

    def _on_async_frame(self, fidx: int):
        if fidx == self.current_frame:
            self._show_frame(fidx)

    def _on_propagate(self):
        if self.engine.video is None:
            return
        try:
            self.engine.propagate(
                self.current_object, self.current_frame,
                on_frame_ready=lambda i, _a: self._signals.frame_ready.emit(i))
            self.statusBar().showMessage("Propagating…")
        except ValueError as exc:
            QMessageBox.warning(self, "Propagate", str(exc))

    def _on_refine(self):
        if self.engine.video is None:
            return
        self.engine.refine_range(
            self.current_object, (0, self.engine.doc.num_frames),
            on_frame_ready=lambda i, _a: self._signals.frame_ready.emit(i))
        self.statusBar().showMessage("Refining edges…")

    def _on_export(self):
        if self.engine.video is None:
            return
        fmt_box = QComboBox()
        fmt_box.addItems(["png_seq", "prores4444", "webm_vp9"])
        green = QCheckBox("Composite over green screen instead of alpha")
        dlg = QMessageBox(self)
        dlg.setWindowTitle("Export")
        dlg.setText("Choose format:")
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(fmt_box)
        v.addWidget(green)
        dlg.layout().addWidget(w, 1, 1)
        dlg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        if dlg.exec() != QMessageBox.Ok:
            return
        fmt = fmt_box.currentText()
        if fmt == "png_seq":
            out = QFileDialog.getExistingDirectory(self, "Output folder")
        else:
            out, _ = QFileDialog.getSaveFileName(self, "Output file")
        if not out:
            return
        self.engine.export(out, fmt=fmt, green_screen=green.isChecked())
        self.statusBar().showMessage(f"Exporting {fmt} → {out}")
