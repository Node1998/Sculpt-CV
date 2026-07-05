"""MaskEngine: the API surface between the UI layer and everything else.

Threading model
---------------
* apply_stroke() is synchronous (must return inside the 200 ms budget).
* propagate(), refine_range(), export() run on a single background worker
  thread and return JobHandle objects; results stream back via callbacks.
  One worker (not a pool) keeps GPU memory use bounded and job order sane.
"""
from __future__ import annotations

import logging
import queue
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .backends import SegmentationBackend, make_backend
from .document import MaskDocument
from .export import export_png_sequence, export_video
from .refine import mean_flow_magnitude, refine_alpha
from .strokes import BrushMode, BrushStroke
from .video_io import VideoSource

log = logging.getLogger(__name__)

# Below this IoU between consecutive propagated masks the frame is flagged
# as a likely occlusion / tracking loss so the UI can mark it on the timeline.
_LOW_CONFIDENCE_IOU = 0.5


@dataclass
class JobHandle:
    job_id: str
    kind: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None

    def cancel(self) -> None:
        self.cancel_event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self.done_event.wait(timeout)


class MaskEngine:
    def __init__(self, checkpoint: str | Path | None = None):
        self.backend: SegmentationBackend = make_backend(checkpoint)
        self.video: VideoSource | None = None
        self.doc: MaskDocument | None = None
        # Per-(frame, object) prompt sets so magic-brush clicks accumulate.
        self._prompts: dict[tuple[int, int], dict[str, list]] = {}
        self._jobs: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._job_loop, daemon=True)
        self._worker.start()
        self.low_confidence_frames: dict[int, set[int]] = {}  # object_id -> frames

    # ------------------------------ session ------------------------------ #
    def load_video(self, path: str | Path):
        self.video = VideoSource(path)
        info = self.video.info
        self.doc = MaskDocument(info.width, info.height, info.num_frames)
        self._prompts.clear()
        self.low_confidence_frames.clear()
        return info

    def _require_session(self):
        if self.video is None or self.doc is None:
            raise RuntimeError("No video loaded — call load_video() first.")

    # --------------------------- interactive path ------------------------ #
    def apply_stroke(self, stroke: BrushStroke) -> np.ndarray:
        """Synchronous. Returns the updated composite alpha for the frame."""
        self._require_session()
        if stroke.mode is BrushMode.ERASER:
            self.doc.add_eraser_stroke(stroke)
        else:
            key = (stroke.frame_idx, stroke.object_id)
            p = self._prompts.setdefault(key, {"pos": [], "neg": []})
            frame = self.video.frame(stroke.frame_idx)
            pts = stroke.denormalized(self.doc.width, self.doc.height)
            (p["pos"] if stroke.mode is BrushMode.MAGIC_ADD else p["neg"]).extend(pts)
            prev = self.doc._layer(*key).neural_alpha
            alpha = self.backend.segment_frame(frame, p["pos"], p["neg"], prev)
            self.doc.set_neural_mask(stroke.frame_idx, stroke.object_id, alpha)
        return self.doc.composite_alpha(stroke.frame_idx, stroke.object_id)

    def undo(self, frame_idx: int) -> np.ndarray:
        self._require_session()
        self.doc.undo()
        return self.doc.composite_alpha_all(frame_idx)

    def redo(self, frame_idx: int) -> np.ndarray:
        self._require_session()
        self.doc.redo()
        return self.doc.composite_alpha_all(frame_idx)

    # ------------------------------ async jobs --------------------------- #
    def _submit(self, kind: str, fn) -> JobHandle:
        handle = JobHandle(job_id=uuid.uuid4().hex[:8], kind=kind)
        self._jobs.put((handle, fn))
        return handle

    def _job_loop(self):
        while True:
            handle, fn = self._jobs.get()
            try:
                if not handle.cancel_event.is_set():
                    fn(handle)
            except Exception as exc:  # surfaced via handle, never kills worker
                log.exception("job %s failed", handle.job_id)
                handle.error = exc
            finally:
                handle.done_event.set()

    def propagate(self, object_id: int, from_frame: int,
                  frame_range: tuple[int, int] | None = None,
                  on_frame_ready: Callable[[int, np.ndarray], None] | None = None
                  ) -> JobHandle:
        """Propagate the keyframe mask across frames on the worker thread."""
        self._require_session()
        seed = self.doc._layer(from_frame, object_id).neural_alpha
        if seed is None:
            raise ValueError(f"No mask on frame {from_frame} to propagate.")
        start, stop = frame_range or (0, self.doc.num_frames)

        def run(handle: JobHandle):
            prev = {"alpha": seed}

            def sink(fidx: int, alpha: np.ndarray):
                if handle.cancel_event.is_set():
                    return
                # IoU vs previous mask as a cheap confidence proxy; SAM2's
                # own IoU head could replace this when available.
                inter = np.logical_and(alpha > 127, prev["alpha"] > 127).sum()
                union = np.logical_or(alpha > 127, prev["alpha"] > 127).sum()
                if union > 0 and inter / union < _LOW_CONFIDENCE_IOU:
                    self.low_confidence_frames.setdefault(object_id, set()).add(fidx)
                prev["alpha"] = alpha
                self.doc.set_neural_mask(fidx, object_id, alpha, undoable=False)
                if on_frame_ready:
                    on_frame_ready(fidx, alpha)

            self.backend.propagate(self.video.frames(start, stop),
                                   from_frame, seed, sink)

        return self._submit("propagate", run)

    def refine_range(self, object_id: int, frame_range: tuple[int, int],
                     mode: str = "guided",
                     on_frame_ready: Callable[[int, np.ndarray], None] | None = None
                     ) -> JobHandle:
        """Trimap + guided-filter refinement, motion-blur aware."""
        self._require_session()
        start, stop = frame_range

        def run(handle: JobHandle):
            prev_gray = None
            for fidx in range(start, stop):
                if handle.cancel_event.is_set():
                    return
                layer = self.doc._layer(fidx, object_id)
                if layer.neural_alpha is None:
                    continue
                frame = self.video.frame(fidx)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                flow_mag = (mean_flow_magnitude(prev_gray, gray, layer.neural_alpha)
                            if prev_gray is not None else None)
                refined = refine_alpha(frame, layer.neural_alpha,
                                       flow_mag=flow_mag, mode=mode)
                self.doc.set_neural_mask(fidx, object_id, refined, undoable=False)
                if on_frame_ready:
                    on_frame_ready(fidx, refined)
                prev_gray = gray

        return self._submit("refine", run)

    def export(self, out_path: str | Path, fmt: str = "png_seq",
               green_screen: bool = False,
               frame_range: tuple[int, int] | None = None,
               on_progress: Callable[[int], None] | None = None) -> JobHandle:
        self._require_session()
        start, stop = frame_range or (0, self.doc.num_frames)

        def gen():
            for fidx in range(start, stop):
                yield fidx, self.video.frame(fidx), self.doc.composite_alpha_all(fidx)

        def run(handle: JobHandle):
            if fmt == "png_seq":
                export_png_sequence(gen(), out_path, green_screen, on_progress)
            else:
                export_video(gen(), out_path, fmt, self.video.info.fps,
                             green_screen, on_progress)

        return self._submit("export", run)
