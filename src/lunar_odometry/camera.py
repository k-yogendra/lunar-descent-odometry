"""Camera and mission constants that give the reconstruction its metric scale."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Camera:
    """What must be known besides the images.

    Images alone fix the trajectory only up to scale. One altitude reading
    (``anchor_altitude_m`` at ``anchor_frame``) sets the scale of everything,
    the focal length converts image shifts into ground distances, and the
    frame interval converts frames into seconds. Any of them may be None;
    the reconstruction then stays relative in that respect.
    """
    focal_length_px: float | None = None       # at full image resolution
    frame_interval_s: float | None = None
    anchor_frame: int | None = None
    anchor_altitude_m: float | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "Camera":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{key: values.get(key) for key in cls.__dataclass_fields__})

    def focal_at(self, scale: float) -> float | None:
        """Focal length in pixels of images resized by ``scale``."""
        return None if self.focal_length_px is None else self.focal_length_px * scale
