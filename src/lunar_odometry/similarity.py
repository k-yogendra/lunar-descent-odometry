"""Frame-to-frame camera motion as a 2D similarity transform.

A camera looking straight down at flat ground sees the ground move, between
two frames, by a similarity about the image centre ``c``:

    x' - c = s R(theta) (x - c) + t

``s`` is the zoom, which equals the ratio of the two altitudes
``Z_k / Z_k+1``; ``theta`` is the lander's turn about the vertical; ``t`` is
the image shift caused by horizontal travel.

Treating points as complex numbers ``z = x + iy`` turns the model into the
line ``z' = a z + t`` with ``a = s e^(i theta)``, whose least-squares fit is
the ordinary regression formula. No iterative solver is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_complex(points: np.ndarray, origin: np.ndarray) -> np.ndarray:
    centred = np.asarray(points, dtype=float).reshape(-1, 2) - origin
    return centred[:, 0] + 1j * centred[:, 1]


@dataclass(frozen=True)
class Similarity:
    """Zoom, rotation (radians) and shift ``(tx, ty)`` in pixels, about an image origin."""
    zoom: float = 1.0
    rotation: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)

    def apply(self, points: np.ndarray, origin: np.ndarray) -> np.ndarray:
        """Where the transform sends ``points`` (N, 2)."""
        moved = (self.zoom * np.exp(1j * self.rotation) * _as_complex(points, origin)
                 + complex(*self.shift))
        return np.stack([moved.real, moved.imag], axis=1) + origin


@dataclass(frozen=True)
class RobustFit:
    model: Similarity
    inliers: np.ndarray        # (N,) bool
    residuals: np.ndarray      # (N,) pixels, under the final model


def fit_similarity(points0: np.ndarray, points1: np.ndarray, origin: np.ndarray) -> Similarity:
    """Least-squares similarity taking ``points0`` to ``points1`` (N >= 2)."""
    z0, z1 = _as_complex(points0, origin), _as_complex(points1, origin)
    m0, m1 = z0.mean(), z1.mean()
    spread = np.sum(np.abs(z0 - m0) ** 2)
    if spread < 1e-12:
        raise ValueError("cannot fit a similarity to coincident points")
    a = np.sum(np.conj(z0 - m0) * (z1 - m1)) / spread
    t = m1 - a * m0
    return Similarity(float(np.abs(a)), float(np.angle(a)), (float(t.real), float(t.imag)))


def fit_similarity_robust(points0: np.ndarray, points1: np.ndarray, origin: np.ndarray,
                          rounds: int = 4, tolerance: float = 3.0,
                          min_threshold: float = 1.0) -> RobustFit:
    """Similarity fit that ignores wrong tracks.

    Iteratively trimmed least squares: fit, measure every track's residual,
    keep the tracks within ``tolerance`` times the median residual of the
    current inliers (never less than ``min_threshold`` pixels), and refit.
    The median is a scale estimate that the outliers themselves cannot
    inflate, so a few rounds are enough to shed them.
    """
    p0 = np.asarray(points0, dtype=float).reshape(-1, 2)
    p1 = np.asarray(points1, dtype=float).reshape(-1, 2)
    if len(p0) < 3:
        raise ValueError("a robust similarity fit needs at least 3 tracks")
    inliers = np.ones(len(p0), dtype=bool)
    for _ in range(rounds):
        model = fit_similarity(p0[inliers], p1[inliers], origin)
        residuals = np.linalg.norm(model.apply(p0, origin) - p1, axis=1)
        inliers = residuals < max(tolerance * np.median(residuals[inliers]), min_threshold)
        if inliers.sum() < 3:                   # degenerate round: fall back to the 3 best tracks
            inliers = residuals <= np.partition(residuals, 2)[2]
    model = fit_similarity(p0[inliers], p1[inliers], origin)
    residuals = np.linalg.norm(model.apply(p0, origin) - p1, axis=1)
    return RobustFit(model, inliers, residuals)
