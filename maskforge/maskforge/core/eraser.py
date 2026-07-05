"""Deterministic EDGE ERASER brush.

No ML anywhere in this module: the same stroke always produces the same
result, which makes cleanup predictable and undo/redo trivially replayable.

Model
-----
A stroke is rasterized as a sequence of radial "stamps" along the stroke
polyline. Each stamp has:

  radius        = size_px / 2
  hard core     = radius * hardness   -> opacity 1.0
  falloff ring  = hard core .. radius -> smoothstep opacity 1 -> 0
  feather       = additional Gaussian blur of sigma = feather_px / 2

Stamps are combined with a per-stroke max() (so overlapping stamps within a
stroke don't over-darken), and strokes accumulate multiplicatively against
the neural mask:

  alpha_out = alpha_neural * prod_over_strokes(1 - stroke_opacity)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .strokes import BrushStroke

# Spacing between stamps as a fraction of radius. 0.25 is Photoshop-like
# and leaves no scalloping at hardness <= 0.95.
_STAMP_SPACING = 0.25


def _stamp_kernel(size_px: float, hardness: float, feather_px: float) -> np.ndarray:
    """Build one float32 stamp in [0, 1], odd square side."""
    radius = max(size_px / 2.0, 0.5)
    pad = int(math.ceil(feather_px * 3))
    half = int(math.ceil(radius)) + pad
    side = 2 * half + 1
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy)

    core = radius * float(np.clip(hardness, 0.0, 1.0))
    if radius - core < 1e-6:
        stamp = (dist <= radius).astype(np.float32)
    else:
        # smoothstep from 1 at core to 0 at radius
        t = np.clip((dist - core) / (radius - core), 0.0, 1.0)
        stamp = 1.0 - (t * t * (3.0 - 2.0 * t))
        stamp[dist > radius] = 0.0

    if feather_px > 0.25:
        sigma = feather_px / 2.0
        k = 2 * int(math.ceil(sigma * 3)) + 1
        stamp = cv2.GaussianBlur(stamp, (k, k), sigma)
        m = stamp.max()
        if m > 1e-6:
            stamp /= m
    return stamp.astype(np.float32)


def _resample_polyline(pts: list[tuple[float, float]], spacing: float) -> list[tuple[float, float]]:
    """Resample a polyline at fixed arc-length spacing (includes endpoints)."""
    if len(pts) == 1:
        return list(pts)
    out = [pts[0]]
    carry = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-9:
            continue
        d = spacing - carry
        while d <= seg:
            t = d / seg
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
            d += spacing
        carry = seg - (d - spacing)
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def rasterize_stroke_opacity(stroke: BrushStroke, width: int, height: int) -> np.ndarray:
    """Rasterize one eraser stroke into a float32 HxW opacity map in [0, 1]."""
    op = np.zeros((height, width), dtype=np.float32)
    stamp = _stamp_kernel(stroke.size_px, stroke.hardness, stroke.feather_px)
    half = stamp.shape[0] // 2
    spacing = max(_STAMP_SPACING * stroke.size_px / 2.0, 1.0)

    for cx, cy in _resample_polyline(stroke.denormalized(width, height), spacing):
        ix, iy = int(round(cx)), int(round(cy))
        x0, x1 = ix - half, ix + half + 1
        y0, y1 = iy - half, iy + half + 1
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1 = stamp.shape[1] - max(0, x1 - width)
        sy1 = stamp.shape[0] - max(0, y1 - height)
        if sx0 >= sx1 or sy0 >= sy1:
            continue  # stamp fully off-canvas
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, x1), min(height, y1)
        region = op[y0:y1, x0:x1]
        np.maximum(region, stamp[sy0:sy1, sx0:sx1], out=region)
    return op


def apply_eraser_layer(neural_alpha: np.ndarray,
                       strokes: list[BrushStroke]) -> np.ndarray:
    """Composite eraser strokes over a neural mask.

    Non-destructive: neural_alpha is never modified, so re-running
    segmentation/propagation cannot destroy manual cleanup.
    """
    if not strokes:
        return neural_alpha.copy()
    h, w = neural_alpha.shape[:2]
    keep = np.ones((h, w), dtype=np.float32)
    for s in strokes:
        keep *= (1.0 - rasterize_stroke_opacity(s, w, h))
    out = neural_alpha.astype(np.float32) * keep
    return np.clip(out, 0, 255).astype(np.uint8)
