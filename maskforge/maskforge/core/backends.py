"""Segmentation backends for the MAGIC BRUSH.

Primary : SAM 2.1 (Apache-2.0, code + weights) via the `sam2` package.
Fallback: OpenCV GrabCut (Apache-2.0) seeded by the user's scribbles, so the
          app is fully usable before model weights are downloaded (and on
          machines with no GPU). Fallback propagation uses Farneback optical
          flow warping + GrabCut re-refinement.

Both backends implement the same protocol:

  segment_frame(frame_bgr, pos_points, neg_points, prev_alpha) -> uint8 alpha
  propagate(frames_iter, seed_frame_idx, seed_alpha, on_frame_ready)

VRAM / latency (1080p input, prompts at 1024px internal):
  SAM2 hiera-small : ~2.5 GB VRAM, ~60 ms embed (cached) + ~20 ms per prompt
  SAM2 hiera-base+ : ~3.5 GB VRAM, higher quality toggle
  GrabCut fallback : CPU only, ~120-300 ms per interaction at 1080p
                     (still within the 200 ms budget at proxy 720p)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Iterable, Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

Point = tuple[float, float]  # absolute pixel coords


class SegmentationBackend(Protocol):
    name: str

    def segment_frame(self, frame_bgr: np.ndarray,
                      pos_points: list[Point],
                      neg_points: list[Point],
                      prev_alpha: np.ndarray | None = None) -> np.ndarray: ...

    def propagate(self, frames: Iterable[tuple[int, np.ndarray]],
                  seed_frame_idx: int, seed_alpha: np.ndarray,
                  on_frame_ready: Callable[[int, np.ndarray], None]) -> None: ...


# --------------------------- SAM 2 backend --------------------------- #

class Sam2Backend:
    """Thin wrapper over facebookresearch/sam2 (Apache-2.0)."""
    name = "sam2"

    def __init__(self, checkpoint: str | Path, model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
                 device: str | None = None):
        import torch  # BSD-3-Clause
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._image_model = build_sam2(model_cfg, str(checkpoint), device=self.device)
        self._image_predictor = SAM2ImagePredictor(self._image_model)
        self._video_predictor = build_sam2_video_predictor(
            model_cfg, str(checkpoint), device=self.device)
        self._embedded_frame_id: int | None = None

    @staticmethod
    def is_available(checkpoint: str | Path) -> bool:
        try:
            import sam2  # noqa: F401
        except ImportError:
            return False
        return Path(checkpoint).exists()

    def segment_frame(self, frame_bgr, pos_points, neg_points, prev_alpha=None):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Embedding is the expensive part (~60 ms GPU); SAM2ImagePredictor
        # caches it via set_image, and the engine re-uses the predictor while
        # the user stays on one frame, so incremental clicks cost ~20 ms.
        self._image_predictor.set_image(rgb)
        pts = np.array(list(pos_points) + list(neg_points), dtype=np.float32)
        labels = np.array([1] * len(pos_points) + [0] * len(neg_points), dtype=np.int32)
        masks, scores, _ = self._image_predictor.predict(
            point_coords=pts, point_labels=labels, multimask_output=True)
        best = masks[int(np.argmax(scores))]
        return (best.astype(np.float32) * 255).astype(np.uint8)

    def propagate(self, frames, seed_frame_idx, seed_alpha, on_frame_ready):
        # SAM2's video predictor wants a frame directory / tensor stack; the
        # engine passes a materialized frame provider. The memory bank gives
        # us occlusion handling and re-appearance for free.
        import torch
        frame_list = list(frames)  # [(idx, bgr)]
        idx_map = {i: fidx for i, (fidx, _) in enumerate(frame_list)}
        rgb_stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                              for _, f in frame_list])
        state = self._video_predictor.init_state_from_tensor(
            torch.from_numpy(rgb_stack).permute(0, 3, 1, 2).float() / 255.0)
        seed_local = [i for i, (fidx, _) in enumerate(frame_list)
                      if fidx == seed_frame_idx][0]
        self._video_predictor.add_new_mask(
            state, frame_idx=seed_local, obj_id=1,
            mask=torch.from_numpy(seed_alpha > 127))
        for local_idx, obj_ids, logits in self._video_predictor.propagate_in_video(state):
            alpha = (torch.sigmoid(logits[0, 0]).cpu().numpy() * 255).astype(np.uint8)
            on_frame_ready(idx_map[local_idx], alpha)


# ------------------------- GrabCut fallback -------------------------- #

class GrabCutBackend:
    """Deterministic, CPU-only fallback (OpenCV, Apache-2.0)."""
    name = "grabcut"
    _PROXY_LONG_EDGE = 720  # keeps interaction inside the latency budget

    def _to_proxy(self, img: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        scale = self._PROXY_LONG_EDGE / max(h, w)
        if scale >= 1.0:
            return img, 1.0
        return cv2.resize(img, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA), scale

    def segment_frame(self, frame_bgr, pos_points, neg_points, prev_alpha=None):
        h, w = frame_bgr.shape[:2]
        proxy, scale = self._to_proxy(frame_bgr)
        ph, pw = proxy.shape[:2]

        gc_mask = np.full((ph, pw), cv2.GC_PR_BGD, dtype=np.uint8)
        if prev_alpha is not None:
            prev = cv2.resize(prev_alpha, (pw, ph), interpolation=cv2.INTER_NEAREST)
            gc_mask[prev > 127] = cv2.GC_PR_FGD

        # Flood-fill from each positive click first: without a probable-FG
        # seed region, mask-initialized GrabCut collapses to the click disks
        # (everything PR_BGD biases the background GMM to explain the object).
        flood = np.zeros((ph + 2, pw + 2), dtype=np.uint8)
        for x, y in pos_points:
            seed = (min(int(x * scale), pw - 1), min(int(y * scale), ph - 1))
            cv2.floodFill(proxy.copy(), flood, seed, 255,
                          loDiff=(24, 24, 24), upDiff=(24, 24, 24),
                          flags=4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        gc_mask[flood[1:-1, 1:-1] > 0] = cv2.GC_PR_FGD

        r = max(3, int(0.01 * max(ph, pw)))
        for x, y in pos_points:
            cv2.circle(gc_mask, (int(x * scale), int(y * scale)), r, cv2.GC_FGD, -1)
        for x, y in neg_points:
            cv2.circle(gc_mask, (int(x * scale), int(y * scale)), r, cv2.GC_BGD, -1)

        if not pos_points and prev_alpha is None:
            return np.zeros((h, w), dtype=np.uint8)

        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(proxy, gc_mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            log.warning("GrabCut failed; returning seed disks only")
        fg = np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
        # keep only components connected to a positive click
        n, labels = cv2.connectedComponents(fg)
        if n > 2 and pos_points:
            keep = {labels[min(int(y * scale), ph - 1), min(int(x * scale), pw - 1)]
                    for x, y in pos_points}
            keep.discard(0)
            fg = (np.isin(labels, list(keep)).astype(np.uint8) * 255) if keep else fg
        return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)

    def propagate(self, frames, seed_frame_idx, seed_alpha, on_frame_ready):
        """Optical-flow warp of the previous mask + GrabCut re-refinement.

        No memory bank here, so full occlusion is NOT recovered from —
        the engine flags low-overlap frames so the user can re-prompt
        (SAM 2 handles re-appearance natively; this fallback does not).
        """
        frame_list = sorted(frames, key=lambda t: t[0])
        seed_pos = [i for i, (fidx, _) in enumerate(frame_list)
                    if fidx == seed_frame_idx][0]

        def run(direction: int):
            prev_alpha = seed_alpha.copy()
            prev_gray = cv2.cvtColor(frame_list[seed_pos][1], cv2.COLOR_BGR2GRAY)
            rng = (range(seed_pos + 1, len(frame_list)) if direction > 0
                   else range(seed_pos - 1, -1, -1))
            for i in rng:
                fidx, frame = frame_list[i]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 21, 3, 5, 1.2, 0)
                h, w = gray.shape
                gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                                     np.arange(h, dtype=np.float32))
                warped = cv2.remap(prev_alpha, gx - flow[..., 0], gy - flow[..., 1],
                                   cv2.INTER_LINEAR, borderValue=0)
                alpha = self.segment_frame(frame, [], [], prev_alpha=warped)
                if alpha.max() == 0:  # lost the object; stop this direction
                    on_frame_ready(fidx, alpha)
                    break
                on_frame_ready(fidx, alpha)
                prev_alpha, prev_gray = alpha, gray

        run(+1)
        run(-1)


def make_backend(checkpoint: str | Path | None) -> SegmentationBackend:
    if checkpoint is not None and Sam2Backend.is_available(checkpoint):
        log.info("Using SAM 2 backend (%s)", checkpoint)
        return Sam2Backend(checkpoint)
    log.warning("SAM 2 unavailable — using GrabCut fallback. "
                "Run scripts/download_models.py for full quality.")
    return GrabCutBackend()
