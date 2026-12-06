"""Shi-Tomasi "good features to track".

A window can be tracked reliably only if its structure tensor

    G = sum over the window of [[Ix*Ix, Ix*Iy], [Ix*Iy, Iy*Iy]]

is well conditioned, i.e. both eigenvalues are large: brightness then changes
in every direction and the window looks different wherever it moves. The
smaller eigenvalue is therefore used as a trackability score. ``G`` is the
same matrix Lucas-Kanade inverts, so a high score means a stable flow solve.
"""

from __future__ import annotations

import numpy as np

from lunar_odometry.gradients import spatial_gradients


def structure_tensor(ix: np.ndarray, iy: np.ndarray, x: int, y: int, radius: int) -> np.ndarray:
    """The 2x2 structure tensor of the window centred on pixel ``(x, y)``."""
    r = radius
    wx = ix[y - r:y + r + 1, x - r:x + r + 1]
    wy = iy[y - r:y + r + 1, x - r:x + r + 1]
    return np.array([[np.sum(wx * wx), np.sum(wx * wy)],
                     [np.sum(wx * wy), np.sum(wy * wy)]])


def min_eigenvalue(G: np.ndarray) -> float:
    """Trackability score of one structure tensor: its smaller eigenvalue."""
    return float(np.linalg.eigvalsh(G)[0])


def window_sums(a: np.ndarray, radius: int) -> np.ndarray:
    """Sum of ``a`` over every ``(2r + 1)`` x ``(2r + 1)`` window, via an integral image.

    Entry ``[i, j]`` is the sum for the window centred on pixel
    ``(x, y) = (j + r, i + r)``, so the result has shape ``(H - 2r, W - 2r)``.
    """
    n = 2 * radius + 1
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)    # s[i, j] = sum of a[:i, :j]
    return s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]


def trackability(image: np.ndarray, radius: int = 3) -> np.ndarray:
    """Smaller eigenvalue of the structure tensor of every window that fits the image.

    All windows are scored at once: the three tensor entries come from
    integral images, and the smaller eigenvalue of ``[[a, b], [b, c]]`` has the
    closed form ``(a + c) / 2 - sqrt(((a - c) / 2)^2 + b^2)``. This replaces
    a per-pixel eigen-decomposition and is about three orders of magnitude
    faster. Shape ``(H - 2r, W - 2r)``, see :func:`window_sums` for the layout.
    """
    ix, iy = spatial_gradients(image)
    a = window_sums(ix * ix, radius)
    b = window_sums(ix * iy, radius)
    c = window_sums(iy * iy, radius)
    return (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)


def select_features(image: np.ndarray, max_points: int = 200, window_radius: int = 3,
                    min_distance: float = 10, threshold: float | None = None) -> np.ndarray:
    """Pick up to ``max_points`` strong, well-separated points to track.

    Points are taken greedily, strongest first, skipping any candidate closer
    than ``min_distance`` to a point already taken. The spacing keeps the
    points from piling up on one crater rim, so the camera-motion fit sees
    the whole image. Returns an ``(N, 2)`` array of ``[x, y]``.
    """
    r = window_radius
    scores = trackability(image, r)

    # pixel coordinates of each window centre: r <= x < W - r, r <= y < H - r
    ys, xs = np.mgrid[r:image.shape[0] - r, r:image.shape[1] - r]
    scores, xs, ys = scores.ravel(), xs.ravel(), ys.ravel()

    # keep strong enough scores (flat areas score ~0 and are never trackable)
    keep = scores >= threshold if threshold is not None else scores > 1e-12
    scores, xs, ys = scores[keep], xs[keep], ys[keep]

    # strongest first: skip a point if it is too close to one we already kept
    chosen: list[np.ndarray] = []
    for k in np.argsort(-scores):
        p = np.array([xs[k], ys[k]], dtype=float)
        if chosen and np.min(np.linalg.norm(np.array(chosen) - p, axis=1)) < min_distance:
            continue
        chosen.append(p)
        if len(chosen) == max_points:
            break
    return np.array(chosen).reshape(-1, 2)
