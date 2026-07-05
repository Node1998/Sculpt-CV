"""MaskDocument: per-frame mask state + undo/redo command stack.

Layer model (per frame, per object):
  1. neural_alpha  - uint8 HxW from the segmentation backend / propagation
  2. eraser strokes - ordered list of deterministic BrushStroke ops

Final alpha = eraser layer composited over neural layer (see eraser.py).
Keeping the layers separate means propagation can overwrite neural_alpha
without touching manual cleanup, and undo/redo is a plain command stack.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .eraser import apply_eraser_layer
from .strokes import BrushStroke, BrushMode


# ------------------------------ commands ------------------------------ #

class Command:
    """Abstract undoable edit."""
    def apply(self, doc: "MaskDocument") -> None: ...
    def revert(self, doc: "MaskDocument") -> None: ...


@dataclass
class SetNeuralMask(Command):
    frame_idx: int
    object_id: int
    new_alpha: np.ndarray
    _old_alpha: np.ndarray | None = field(default=None, repr=False)

    def apply(self, doc: "MaskDocument") -> None:
        layer = doc._layer(self.frame_idx, self.object_id)
        self._old_alpha = layer.neural_alpha
        layer.neural_alpha = self.new_alpha

    def revert(self, doc: "MaskDocument") -> None:
        doc._layer(self.frame_idx, self.object_id).neural_alpha = self._old_alpha


@dataclass
class AddEraserStroke(Command):
    stroke: BrushStroke

    def apply(self, doc: "MaskDocument") -> None:
        if self.stroke.stroke_id < 0:
            self.stroke.stroke_id = next(doc._stroke_ids)
        layer = doc._layer(self.stroke.frame_idx, self.stroke.object_id)
        layer.eraser_strokes.append(self.stroke)

    def revert(self, doc: "MaskDocument") -> None:
        layer = doc._layer(self.stroke.frame_idx, self.stroke.object_id)
        layer.eraser_strokes = [s for s in layer.eraser_strokes
                                if s.stroke_id != self.stroke.stroke_id]


# ------------------------------ document ------------------------------ #

@dataclass
class _FrameObjectLayer:
    neural_alpha: np.ndarray | None = None
    eraser_strokes: list[BrushStroke] = field(default_factory=list)


class MaskDocument:
    def __init__(self, width: int, height: int, num_frames: int):
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self._layers: dict[tuple[int, int], _FrameObjectLayer] = {}
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._stroke_ids = itertools.count(1)

    # -- layer access -- #
    def _layer(self, frame_idx: int, object_id: int) -> _FrameObjectLayer:
        key = (frame_idx, object_id)
        if key not in self._layers:
            self._layers[key] = _FrameObjectLayer()
        return self._layers[key]

    def object_ids(self) -> list[int]:
        return sorted({oid for (_, oid) in self._layers})

    def keyframes(self, object_id: int) -> list[int]:
        return sorted(f for (f, oid), layer in self._layers.items()
                      if oid == object_id and layer.neural_alpha is not None)

    # -- edits (all go through the command stack) -- #
    def execute(self, cmd: Command) -> None:
        cmd.apply(self)
        self._undo.append(cmd)
        self._redo.clear()

    def set_neural_mask(self, frame_idx: int, object_id: int,
                        alpha: np.ndarray, *, undoable: bool = True) -> None:
        alpha = np.ascontiguousarray(alpha, dtype=np.uint8)
        cmd = SetNeuralMask(frame_idx, object_id, alpha)
        if undoable:
            self.execute(cmd)
        else:
            # Propagation streams hundreds of frames; recording each as an
            # undo step would be noise. Propagation jobs are undone at the
            # job level by the engine instead.
            cmd.apply(self)

    def add_eraser_stroke(self, stroke: BrushStroke) -> None:
        assert stroke.mode is BrushMode.ERASER
        self.execute(AddEraserStroke(stroke))

    def undo(self) -> bool:
        if not self._undo:
            return False
        cmd = self._undo.pop()
        cmd.revert(self)
        self._redo.append(cmd)
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        cmd = self._redo.pop()
        cmd.apply(self)
        self._undo.append(cmd)
        return True

    # -- compositing -- #
    def composite_alpha(self, frame_idx: int, object_id: int) -> np.ndarray:
        """Final 8-bit alpha for one object on one frame."""
        layer = self._layer(frame_idx, object_id)
        base = (layer.neural_alpha if layer.neural_alpha is not None
                else np.zeros((self.height, self.width), dtype=np.uint8))
        return apply_eraser_layer(base, layer.eraser_strokes)

    def composite_alpha_all(self, frame_idx: int) -> np.ndarray:
        """Union of all objects' alphas (max blend) for export."""
        out = np.zeros((self.height, self.width), dtype=np.uint8)
        for oid in self.object_ids():
            np.maximum(out, self.composite_alpha(frame_idx, oid), out=out)
        return out
