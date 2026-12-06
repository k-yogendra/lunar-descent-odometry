"""Sub-pixel image sampling."""

from __future__ import annotations

import numpy as np


def bilinear(image: np.ndarray, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly interpolate ``image`` at real-valued positions.

    ``x`` (columns) and ``y`` (rows) are arrays of equal shape. Returns
    ``(values, inside)``: the interpolated values and a boolean mask that is
    False where a position lies outside the image (the value there is 0).
    """
    image = np.asarray(image, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rows, cols = image.shape
    inside = (x >= 0) & (x <= cols - 1) & (y >= 0) & (y <= rows - 1)

    # Clamp so every lookup is legal; the mask zeroes the clamped samples.
    x = np.clip(x, 0, cols - 1)
    y = np.clip(y, 0, rows - 1)
    left = np.minimum(x.astype(np.intp), cols - 2) if cols > 1 else np.zeros(x.shape, np.intp)
    top = np.minimum(y.astype(np.intp), rows - 2) if rows > 1 else np.zeros(y.shape, np.intp)
    right = np.minimum(left + 1, cols - 1)
    bottom = np.minimum(top + 1, rows - 1)
    fx, fy = x - left, y - top

    upper = image[top, left] + fx * (image[top, right] - image[top, left])
    lower = image[bottom, left] + fx * (image[bottom, right] - image[bottom, left])
    return np.where(inside, upper + fy * (lower - upper), 0.0), inside


def shift_image(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Move the image content by ``(dx, dy)`` pixels: ``out(x, y) = image(x - dx, y - dy)``.

    Used to build synthetic image pairs with a known ground-truth flow.
    """
    yy, xx = np.indices(image.shape, dtype=np.float64)
    values, _ = bilinear(image, xx - dx, yy - dy)
    return values


def patch_grid(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer offsets ``(dx, dy)`` of a square ``(2r + 1)`` x ``(2r + 1)`` window."""
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return dx, dy
