import numpy as np
import pytest

from maskforge.core.eraser import (_stamp_kernel, apply_eraser_layer,
                                   rasterize_stroke_opacity)
from maskforge.core.strokes import BrushMode, BrushStroke


def stroke(points, **kw):
    kw.setdefault("size_px", 40)
    kw.setdefault("hardness", 0.8)
    kw.setdefault("feather_px", 4)
    return BrushStroke(frame_idx=0, points=points, mode=BrushMode.ERASER, **kw)


def test_stamp_core_is_opaque_and_edges_fall_off():
    stamp = _stamp_kernel(size_px=40, hardness=0.5, feather_px=0)
    c = stamp.shape[0] // 2
    assert stamp[c, c] == pytest.approx(1.0)
    assert stamp[c, c + 8] == pytest.approx(1.0)   # inside hard core (r=10)
    assert 0.0 < stamp[c, c + 15] < 1.0            # falloff ring
    assert stamp[c, c + 20] == 0.0                 # at/beyond radius (r=20)


def test_hardness_one_is_binary_disk():
    stamp = _stamp_kernel(size_px=20, hardness=1.0, feather_px=0)
    assert set(np.unique(stamp)) <= {0.0, 1.0}


def test_determinism():
    s = stroke([(0.3, 0.3), (0.7, 0.7)])
    a = rasterize_stroke_opacity(s, 200, 100)
    b = rasterize_stroke_opacity(s, 200, 100)
    assert np.array_equal(a, b)


def test_stroke_erases_along_path_only():
    base = np.full((100, 200), 255, np.uint8)
    out = apply_eraser_layer(base, [stroke([(0.25, 0.5), (0.75, 0.5)],
                                           size_px=20, feather_px=0)])
    assert out[50, 100] == 0          # on the path -> fully erased
    assert out[5, 5] == 255           # far corner untouched
    assert base[50, 100] == 255       # non-destructive: base unchanged


def test_strokes_accumulate_multiplicatively():
    base = np.full((100, 100), 255, np.uint8)
    soft = stroke([(0.5, 0.5)], size_px=60, hardness=0.0, feather_px=0)
    one = apply_eraser_layer(base, [soft])
    two = apply_eraser_layer(base, [soft, soft])
    ring = (30, 50)  # inside falloff
    assert 0 < one[ring] < 255
    assert two[ring] <= one[ring]     # second pass erases more


def test_offcanvas_stroke_is_safe():
    base = np.full((50, 50), 255, np.uint8)
    out = apply_eraser_layer(base, [stroke([(-0.5, -0.5), (1.5, 1.5)])])
    assert out.shape == base.shape    # no crash; diagonal partly erased
    assert out[25, 25] < 255
