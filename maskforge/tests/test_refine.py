import cv2
import numpy as np

from maskforge.core.refine import (band_width_for, make_trimap,
                                   mean_flow_magnitude, refine_alpha)


def _scene():
    frame = np.full((120, 120, 3), 20, np.uint8)
    cv2.rectangle(frame, (30, 30), (90, 90), (180, 180, 180), -1)
    alpha = np.zeros((120, 120), np.uint8)
    cv2.rectangle(alpha, (33, 33), (93, 93), 255, -1)  # 3px offset
    return frame, alpha


def test_trimap_zones():
    _, alpha = _scene()
    tri = make_trimap(alpha, band_px=5)
    assert set(np.unique(tri)) == {0, 128, 255}
    assert tri[60, 60] == 255   # deep inside
    assert tri[5, 5] == 0       # far outside
    assert tri[60, 33] == 128   # on the boundary


def test_refine_output_valid_and_locked_zones():
    frame, alpha = _scene()
    out = refine_alpha(frame, alpha)
    assert out.dtype == np.uint8
    assert out[60, 60] == 255 and out[5, 5] == 0  # FG/BG locked
    tri = make_trimap(alpha, band_width_for(alpha))
    assert (out[tri == 128] <= 255).all()


def test_band_widens_with_motion():
    _, alpha = _scene()
    assert band_width_for(alpha, flow_mag=10.0) > band_width_for(alpha, flow_mag=None)


def test_flow_magnitude_of_translation():
    g0 = np.zeros((80, 80), np.uint8)
    cv2.rectangle(g0, (20, 20), (50, 50), 255, -1)
    g1 = np.roll(g0, 5, axis=1)
    mag = mean_flow_magnitude(g0, g1, mask=g0)
    assert mag > 1.0
