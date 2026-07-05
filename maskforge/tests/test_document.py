import numpy as np

from maskforge.core.document import MaskDocument
from maskforge.core.strokes import BrushMode, BrushStroke


def _doc():
    return MaskDocument(width=64, height=64, num_frames=10)


def test_neural_mask_undo_redo():
    doc = _doc()
    m1 = np.full((64, 64), 255, np.uint8)
    m2 = np.zeros((64, 64), np.uint8)
    doc.set_neural_mask(0, 1, m1)
    doc.set_neural_mask(0, 1, m2)
    assert doc.composite_alpha(0, 1).max() == 0
    assert doc.undo()
    assert doc.composite_alpha(0, 1).max() == 255
    assert doc.redo()
    assert doc.composite_alpha(0, 1).max() == 0


def test_eraser_stroke_undo_restores_mask():
    doc = _doc()
    doc.set_neural_mask(0, 1, np.full((64, 64), 255, np.uint8))
    doc.add_eraser_stroke(BrushStroke(
        frame_idx=0, points=[(0.5, 0.5)], mode=BrushMode.ERASER,
        size_px=30, hardness=1.0, feather_px=0))
    assert doc.composite_alpha(0, 1)[32, 32] == 0
    doc.undo()
    assert doc.composite_alpha(0, 1)[32, 32] == 255


def test_new_edit_clears_redo_stack():
    doc = _doc()
    doc.set_neural_mask(0, 1, np.full((64, 64), 255, np.uint8))
    doc.undo()
    doc.set_neural_mask(0, 1, np.full((64, 64), 128, np.uint8))
    assert not doc.redo()


def test_propagation_writes_are_not_undoable():
    doc = _doc()
    for f in range(5):
        doc.set_neural_mask(f, 1, np.full((64, 64), 255, np.uint8),
                            undoable=False)
    assert not doc.undo()
    assert doc.keyframes(1) == [0, 1, 2, 3, 4]


def test_multi_object_union():
    doc = _doc()
    a = np.zeros((64, 64), np.uint8); a[:, :32] = 255
    b = np.zeros((64, 64), np.uint8); b[:, 32:] = 255
    doc.set_neural_mask(0, 1, a)
    doc.set_neural_mask(0, 2, b)
    assert doc.composite_alpha_all(0).min() == 255
