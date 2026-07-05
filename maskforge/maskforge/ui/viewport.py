"""Viewport widget: shows the frame with a red mask overlay and captures
brush gestures, emitting normalized-coordinate strokes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF
from PySide6.QtGui import QImage, QPainter, QPixmap, QColor, QPen
from PySide6.QtWidgets import QWidget

from ..core.strokes import BrushMode

OVERLAY_COLOR = (255, 40, 40)  # RGB red, Premiere-style
OVERLAY_OPACITY = 0.45


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    h, w = bgr.shape[:2]
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class Viewport(QWidget):
    stroke_finished = Signal(list, object)  # normalized points, BrushMode

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self._frame: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._stroke_pts: list[tuple[float, float]] = []
        self.brush_mode = BrushMode.MAGIC_ADD
        self.brush_size_px = 40.0
        self._cursor_pos: QPointF | None = None

    # ------------------------------ data in ------------------------------ #
    def set_frame(self, frame_bgr: np.ndarray, alpha: np.ndarray | None):
        self._frame = frame_bgr
        self._alpha = alpha
        self._rebuild_pixmap()
        self.update()

    def set_alpha(self, alpha: np.ndarray):
        self._alpha = alpha
        self._rebuild_pixmap()
        self.update()

    def _rebuild_pixmap(self):
        if self._frame is None:
            self._pixmap = None
            return
        composite = self._frame.copy()
        if self._alpha is not None:
            a = (self._alpha.astype(np.float32) / 255.0) * OVERLAY_OPACITY
            for c, val in enumerate(reversed(OVERLAY_COLOR)):  # BGR
                composite[..., c] = (composite[..., c] * (1 - a) + val * a)
        self._pixmap = QPixmap.fromImage(bgr_to_qimage(composite))

    # --------------------------- geometry helpers ------------------------ #
    def _image_rect(self):
        if self._pixmap is None:
            return None
        pw, ph = self._pixmap.width(), self._pixmap.height()
        scale = min(self.width() / pw, self.height() / ph)
        w, h = pw * scale, ph * scale
        x = (self.width() - w) / 2
        y = (self.height() - h) / 2
        return x, y, w, h

    def _to_normalized(self, pos: QPointF) -> tuple[float, float] | None:
        rect = self._image_rect()
        if rect is None:
            return None
        x, y, w, h = rect
        nx = (pos.x() - x) / w
        ny = (pos.y() - y) / h
        if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
            return nx, ny
        return None

    # ------------------------------ painting ----------------------------- #
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        rect = self._image_rect()
        if self._pixmap is not None and rect is not None:
            x, y, w, h = rect
            painter.drawPixmap(int(x), int(y), int(w), int(h), self._pixmap)
            # brush cursor ring (eraser only — magic brush is click-based)
            if self._cursor_pos is not None and self.brush_mode is BrushMode.ERASER:
                scale = w / self._pixmap.width()
                r = self.brush_size_px / 2 * scale
                painter.setPen(QPen(QColor(255, 255, 255, 200), 1.5))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(self._cursor_pos, r, r)
        painter.end()

    # ------------------------------ mouse -------------------------------- #
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pt = self._to_normalized(event.position())
            if pt:
                self._stroke_pts = [pt]

    def mouseMoveEvent(self, event):
        self._cursor_pos = event.position()
        if event.buttons() & Qt.LeftButton and self._stroke_pts:
            pt = self._to_normalized(event.position())
            if pt:
                self._stroke_pts.append(pt)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._stroke_pts:
            mode = self.brush_mode
            # Alt temporarily flips add <-> subtract, mirroring Premiere's
            # +/- modifier behavior.
            if event.modifiers() & Qt.AltModifier:
                if mode is BrushMode.MAGIC_ADD:
                    mode = BrushMode.MAGIC_SUBTRACT
                elif mode is BrushMode.MAGIC_SUBTRACT:
                    mode = BrushMode.MAGIC_ADD
            self.stroke_finished.emit(self._stroke_pts, mode)
            self._stroke_pts = []
