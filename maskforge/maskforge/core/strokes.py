"""Brush stroke data model shared between the UI layer and the mask engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class BrushMode(Enum):
    MAGIC_ADD = "magic_add"        # positive prompt to segmentation backend
    MAGIC_SUBTRACT = "magic_sub"   # negative prompt to segmentation backend
    ERASER = "eraser"              # deterministic removal, no ML


@dataclass
class BrushStroke:
    """A single brush gesture.

    Coordinates are normalized to [0, 1] in both axes so strokes are
    resolution-independent (the viewport may show a proxy resolution).
    """
    frame_idx: int
    points: list[tuple[float, float]]
    mode: BrushMode
    object_id: int = 1
    # Eraser-only parameters
    size_px: float = 40.0     # diameter at full output resolution
    hardness: float = 0.8     # 0..1, fraction of radius at full opacity
    feather_px: float = 4.0   # extra gaussian feather applied to the stamp
    stroke_id: int = field(default=-1)  # assigned by MaskDocument

    def denormalized(self, width: int, height: int) -> list[tuple[float, float]]:
        return [(x * (width - 1), y * (height - 1)) for x, y in self.points]
