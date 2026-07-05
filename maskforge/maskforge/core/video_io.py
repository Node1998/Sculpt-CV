"""Video decoding with an LRU frame cache (OpenCV VideoCapture backend)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    num_frames: int
    fps: float


class VideoSource:
    """Random-access frame provider with a bounded BGR frame cache."""

    def __init__(self, path: str | Path, cache_bytes: int = 2 << 30):
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video: {path}")
        self.info = VideoInfo(
            path=str(path),
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            num_frames=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(self._cap.get(cv2.CAP_PROP_FPS)) or 24.0,
        )
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        frame_bytes = self.info.width * self.info.height * 3
        self._max_cached = max(8, cache_bytes // max(frame_bytes, 1))
        self._next_seq_idx = 0  # position of the decoder head

    def frame(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= self.info.num_frames:
            raise IndexError(f"frame {idx} out of range 0..{self.info.num_frames - 1}")
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        if idx != self._next_seq_idx:  # avoid a seek when reading sequentially
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if not ok:
            raise IOError(f"Failed to decode frame {idx} of {self.info.path}")
        self._next_seq_idx = idx + 1
        self._cache[idx] = frame
        while len(self._cache) > self._max_cached:
            self._cache.popitem(last=False)
        return frame

    def frames(self, start: int = 0, stop: int | None = None):
        stop = self.info.num_frames if stop is None else stop
        for i in range(start, stop):
            yield i, self.frame(i)

    def close(self) -> None:
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
