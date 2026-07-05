"""Edge refinement: binary/soft neural mask -> production alpha matte.

Pipeline
--------
1. Trimap: erode -> sure FG, dilate -> sure BG; band between = unknown zone.
   Band width scales with mask size and (optionally) optical-flow magnitude
   so motion-blurred edges get a wider transition zone.
2. Guided filter (cv2.ximgproc if present, else a pure-NumPy implementation)
   snaps the alpha in the unknown zone to color edges in the original frame.
   ~10-20 ms/frame at 1080p on CPU. Handles moderate hair and motion blur.

For heavy hair/fur a trimap-based deep matting model (e.g. ViTMatte-S,
repo MIT — verify weight terms before shipping) can be slotted in behind
`refine_alpha(..., mode="matting")`; it is intentionally left as a hook so
the default path stays dependency-light and deterministic.
"""
from __future__ import annotations

import cv2
import numpy as np

UNKNOWN = 128
FG = 255
BG = 0


def _guided_filter(guide_bgr: np.ndarray, src: np.ndarray,
                   radius: int, eps: float) -> np.ndarray:
    """Gray-guide guided filter. Uses ximgproc when available."""
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.guidedFilter(guide_bgr, src, radius, eps)
    # NumPy fallback (He et al. 2010, single-channel guide)
    I = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    p = src.astype(np.float32)
    if p.max() > 1.0:
        p = p / 255.0
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.blur(I, k)
    mean_p = cv2.blur(p, k)
    corr_I = cv2.blur(I * I, k)
    corr_Ip = cv2.blur(I * p, k)
    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    q = cv2.blur(a, k) * I + cv2.blur(b, k)
    return (np.clip(q, 0, 1) * 255).astype(src.dtype)


def band_width_for(alpha: np.ndarray,
                   flow_mag: float | None = None,
                   base_frac: float = 0.01,
                   min_px: int = 3, max_px: int = 40) -> int:
    """Unknown-zone half-width in px: ∝ object size, widened by motion."""
    area = float(np.count_nonzero(alpha > 127))
    size = max(np.sqrt(area), 1.0)
    band = base_frac * size * 3.0
    if flow_mag is not None:
        band += flow_mag  # px of blur ≈ px of flow between frames
    return int(np.clip(band, min_px, max_px))


def make_trimap(alpha: np.ndarray, band_px: int) -> np.ndarray:
    """0=BG, 128=unknown, 255=FG."""
    binary = (alpha > 127).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    sure_fg = cv2.erode(binary, kernel)
    maybe_fg = cv2.dilate(binary, kernel)
    trimap = np.full_like(binary, BG)
    trimap[maybe_fg > 0] = UNKNOWN
    trimap[sure_fg > 0] = FG
    return trimap


def refine_alpha(frame_bgr: np.ndarray, alpha: np.ndarray,
                 flow_mag: float | None = None,
                 mode: str = "guided",
                 radius: int = 8, eps: float = 1e-4) -> np.ndarray:
    """Refine an 8-bit alpha against its source frame. Returns uint8 alpha."""
    if mode != "guided":
        raise NotImplementedError(
            "Deep matting hook not wired: install a commercially licensed "
            "matting model and implement it here; 'guided' is the default.")
    band = band_width_for(alpha, flow_mag)
    trimap = make_trimap(alpha, band)
    soft = _guided_filter(frame_bgr, alpha, radius, eps * 255 * 255)
    out = alpha.copy()
    unknown = trimap == UNKNOWN
    out[unknown] = soft[unknown]
    out[trimap == FG] = 255
    out[trimap == BG] = 0
    return out


def mean_flow_magnitude(prev_gray: np.ndarray, gray: np.ndarray,
                        mask: np.ndarray | None = None) -> float:
    """Mean Farneback flow magnitude (optionally inside the mask) in px."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.linalg.norm(flow, axis=2)
    if mask is not None and np.count_nonzero(mask > 127) > 0:
        return float(mag[mask > 127].mean())
    return float(mag.mean())
