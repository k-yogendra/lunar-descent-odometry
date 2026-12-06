"""Reading descent-camera frames from disk."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
_NUMBER = re.compile(r"\d+")


def load_gray(path: str | Path, scale: float = 1.0) -> np.ndarray:
    """Read an image as float32 grayscale in [0, 1].

    ``scale`` below 1 area-averages the image down first, which both speeds
    the pipeline up and suppresses sensor noise.
    """
    with Image.open(path) as picture:
        picture = picture.convert("L")
        if scale != 1.0:
            width = max(1, round(picture.width * scale))
            height = max(1, round(picture.height * scale))
            picture = picture.resize((width, height), Image.Resampling.BOX)
        return np.asarray(picture, dtype=np.float32) / 255.0


class FrameSequence:
    """A directory of numbered frames, e.g. ``270.png`` ... ``413.png``.

    The frame number is the last integer in the file name. Frames are read
    lazily, at the scale given to the constructor.
    """

    def __init__(self, directory: str | Path, scale: float = 1.0):
        self.directory = Path(directory)
        self.scale = scale
        if not self.directory.is_dir():
            raise FileNotFoundError(f"frame directory not found: {self.directory}")
        paths: dict[int, Path] = {}
        for path in self.directory.iterdir():
            numbers = _NUMBER.findall(path.stem)
            if path.suffix.lower() in _IMAGE_SUFFIXES and numbers:
                paths[int(numbers[-1])] = path
        if not paths:
            raise FileNotFoundError(f"no numbered image files in {self.directory}")
        self._paths = dict(sorted(paths.items()))

    def __len__(self) -> int:
        return len(self._paths)

    def __contains__(self, index: int) -> bool:
        return index in self._paths

    @property
    def indices(self) -> list[int]:
        """Frame numbers, ascending."""
        return list(self._paths)

    def pairs(self, first: int | None = None, last: int | None = None) -> list[tuple[int, int]]:
        """Consecutive frame pairs ``(k, k + 1)`` between ``first`` and ``last``."""
        lo = self.indices[0] if first is None else first
        hi = self.indices[-1] if last is None else last
        return [(k, k + 1) for k in self.indices if lo <= k and k + 1 <= hi and k + 1 in self]

    def load(self, index: int) -> np.ndarray:
        """Frame ``index`` as a float32 grayscale image."""
        if index not in self._paths:
            raise KeyError(f"frame {index} is not in {self.directory} "
                           f"(have {self.indices[0]} to {self.indices[-1]})")
        return load_gray(self._paths[index], self.scale)
