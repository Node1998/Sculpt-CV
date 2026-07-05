"""End-to-end: synthetic video -> engine -> stroke -> propagate -> export."""
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from maskforge.core.engine import MaskEngine
from maskforge.core.strokes import BrushMode, BrushStroke


@pytest.fixture(scope="module")
def video_path(tmp_path_factory):
    """20 frames of a red square moving over a blue background."""
    path = tmp_path_factory.mktemp("vid") / "test.avi"
    w, h = 160, 120
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (w, h))
    for i in range(20):
        frame = np.full((h, w, 3), (120, 40, 40), np.uint8)
        x = 20 + i * 3
        cv2.rectangle(frame, (x, 40), (x + 40, 80), (0, 0, 220), -1)
        vw.write(frame)
    vw.release()
    return path


def test_full_pipeline(video_path, tmp_path):
    eng = MaskEngine(checkpoint=None)  # forces GrabCut fallback
    info = eng.load_video(video_path)
    assert info.num_frames == 20

    t0 = time.perf_counter()
    alpha = eng.apply_stroke(BrushStroke(
        frame_idx=0, points=[(0.25, 0.5)], mode=BrushMode.MAGIC_ADD))
    dt_ms = (time.perf_counter() - t0) * 1000
    assert alpha[60, 40] > 127, "square should be selected"
    assert alpha[10, 150] < 128, "background should not be"
    assert dt_ms < 1000, f"fallback stroke took {dt_ms:.0f} ms"

    eng.apply_stroke(BrushStroke(
        frame_idx=0, points=[(0.25, 0.42)], mode=BrushMode.ERASER,
        size_px=10, hardness=1.0, feather_px=0))
    assert eng.doc.composite_alpha(0, 1)[50, 40] == 0
    eng.undo(0)
    assert eng.doc.composite_alpha(0, 1)[50, 40] > 127

    seen = []
    job = eng.propagate(1, 0, on_frame_ready=lambda i, a: seen.append(i))
    assert job.wait(timeout=180) and job.error is None
    assert len(seen) >= 15
    a10 = eng.doc.composite_alpha(10, 1)
    assert a10[60, 65] > 127, "square tracked to frame 10 (x=50..90)"

    eng.refine_range(1, (0, 5)).wait(timeout=60)
    out = tmp_path / "png"
    job = eng.export(out, fmt="png_seq", green_screen=True, frame_range=(0, 5))
    assert job.wait(timeout=60) and job.error is None
    files = sorted(Path(out).glob("*.png"))
    assert len(files) == 5
    img = cv2.imread(str(files[0]))
    assert img.shape[2] == 3
    assert tuple(img[10, 150]) == (0, 255, 0), "background is pure green"


def test_export_webm_alpha(video_path, tmp_path):
    eng = MaskEngine(checkpoint=None)
    eng.load_video(video_path)
    eng.apply_stroke(BrushStroke(
        frame_idx=0, points=[(0.25, 0.5)], mode=BrushMode.MAGIC_ADD))
    out = tmp_path / "clip"
    job = eng.export(out, fmt="webm_vp9", frame_range=(0, 3))
    assert job.wait(timeout=180) and job.error is None
    assert (tmp_path / "clip.webm").stat().st_size > 0
