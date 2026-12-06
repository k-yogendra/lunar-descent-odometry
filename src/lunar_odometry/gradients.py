"""Image derivatives: the raw material of optical flow.

For a small motion ``(u, v)`` brightness constancy gives one linear equation
per pixel,

    Ix * u + Iy * v + It = 0,

where ``Ix``, ``Iy`` are the spatial derivatives and ``It`` the change between
the two frames.
"""

from __future__ import annotations

import numpy as np


def spatial_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference derivatives ``(Ix, Iy)`` of an image.

    ``Ix[y, x] = (I[y, x + 1] - I[y, x - 1]) / 2`` and likewise for ``Iy``.
    The one-pixel border, where the difference is undefined, is left at 0.
    """
    image = image.astype(np.float64)
    ix = np.zeros_like(image)
    iy = np.zeros_like(image)
    ix[1:-1, 1:-1] = (image[1:-1, 2:] - image[1:-1, :-2]) / 2    # right neighbour - left neighbour
    iy[1:-1, 1:-1] = (image[2:, 1:-1] - image[:-2, 1:-1]) / 2    # lower neighbour - upper neighbour
    return ix, iy


def temporal_difference(image0: np.ndarray, image1: np.ndarray) -> np.ndarray:
    """``It = I1 - I0``: how much every pixel's brightness changed."""
    return image1.astype(np.float64) - image0.astype(np.float64)
