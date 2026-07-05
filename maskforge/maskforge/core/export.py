"""Export pipeline.

Formats
-------
png_seq      : RGBA PNG per frame (always available; no external deps)
prores4444   : embedded alpha, via ffmpeg `prores_ks -pix_fmt yuva444p10le`
webm_vp9     : embedded alpha, via ffmpeg `libvpx-vp9 -pix_fmt yuva420p`
Any format supports green_screen=True: RGB composited over pure green
(0, 255, 0) instead of embedding alpha — per the product outline, users can
choose a green-screen background for editors that expect keyable footage.

ffmpeg (LGPL build) is invoked as an external process; ProRes/WebM export is
skipped with a clear error if the binary is missing.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

GREEN = np.array([0, 255, 0], dtype=np.uint8)  # BGR pure green


def _composite(frame_bgr: np.ndarray, alpha: np.ndarray,
               green_screen: bool) -> np.ndarray:
    if green_screen:
        a = (alpha.astype(np.float32) / 255.0)[..., None]
        bg = np.empty_like(frame_bgr)
        bg[:] = GREEN
        out = frame_bgr.astype(np.float32) * a + bg.astype(np.float32) * (1 - a)
        return out.astype(np.uint8)  # BGR, no alpha channel
    return np.dstack([frame_bgr, alpha])  # BGRA


def export_png_sequence(frames: Iterable[tuple[int, np.ndarray, np.ndarray]],
                        out_dir: str | Path, green_screen: bool = False,
                        on_progress: Callable[[int], None] | None = None) -> Path:
    """frames yields (frame_idx, bgr, alpha). Writes frame_%06d.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, bgr, alpha in frames:
        img = _composite(bgr, alpha, green_screen)
        ok = cv2.imwrite(str(out_dir / f"frame_{idx:06d}.png"), img)
        if not ok:
            raise IOError(f"PNG write failed for frame {idx}")
        if on_progress:
            on_progress(idx)
    return out_dir


_FFMPEG_ARGS = {
    "prores4444": ["-c:v", "prores_ks", "-profile:v", "4444",
                   "-pix_fmt", "yuva444p10le"],
    "webm_vp9": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
                 "-b:v", "0", "-crf", "24", "-auto-alt-ref", "0"],
}
_EXT = {"prores4444": ".mov", "webm_vp9": ".webm"}


def export_video(frames: Iterable[tuple[int, np.ndarray, np.ndarray]],
                 out_path: str | Path, fmt: str, fps: float,
                 green_screen: bool = False,
                 on_progress: Callable[[int], None] | None = None) -> Path:
    if fmt not in _FFMPEG_ARGS:
        raise ValueError(f"fmt must be one of {list(_FFMPEG_ARGS)}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH — install ffmpeg or "
                           "export as png_seq instead.")
    out_path = Path(out_path).with_suffix(_EXT[fmt])
    # Green-screen output has no alpha channel; use plain yuv pixel formats.
    codec_args = list(_FFMPEG_ARGS[fmt])
    if green_screen:
        codec_args = [a.replace("yuva444p10le", "yuv444p10le")
                       .replace("yuva420p", "yuv420p") for a in codec_args]

    with tempfile.TemporaryDirectory(prefix="maskforge_export_") as tmp:
        export_png_sequence(frames, tmp, green_screen, on_progress)
        pngs = sorted(Path(tmp).glob("frame_*.png"))
        if not pngs:
            raise RuntimeError("No frames were produced for export.")
        start_num = int(pngs[0].stem.split("_")[1])
        cmd = ["ffmpeg", "-y", "-framerate", f"{fps}",
               "-start_number", str(start_num),
               "-i", str(Path(tmp) / "frame_%06d.png"),
               *codec_args, str(out_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{proc.stderr[-2000:]}")
    return out_path
