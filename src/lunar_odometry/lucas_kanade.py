"""Lucas-Kanade optical flow.

Assuming every pixel of a small window moves by the same ``(u, v)``, the
brightness-constancy equations of the window form an over-determined system
``A [u, v]^T = b`` with one row ``[Ix, Iy]`` per pixel and ``b = -It``. Its
least-squares solution is

    [u, v]^T = G^-1 A^T b,      G = A^T A  (the structure tensor).

One solve is only valid for sub-pixel motion, because it linearises the
image. :func:`track_point` therefore iterates: warp the second image by the
current estimate, solve for the remaining motion, repeat.
"""

from __future__ import annotations

import numpy as np

from lunar_odometry.gradients import spatial_gradients
from lunar_odometry.sampling import bilinear, patch_grid

#: Below this smaller eigenvalue of G the window is flat or a straight edge
#: (the aperture problem) and the flow has no unique solution.
MIN_EIGENVALUE = 1e-8


def lucas_kanade_update(ix_window: np.ndarray, iy_window: np.ndarray,
                        it_window: np.ndarray) -> tuple[float, float] | None:
    """One least-squares flow solve over a window.

    Takes same-shaped arrays of ``Ix``, ``Iy`` and ``It``. Returns ``(u, v)``,
    or None when the window has too little texture to be solved.
    """
    A = np.stack([np.ravel(ix_window), np.ravel(iy_window)], axis=1)    # one row [Ix, Iy] per pixel
    b = -np.ravel(it_window)
    G = A.T @ A
    if np.linalg.eigvalsh(G)[0] < MIN_EIGENVALUE:
        return None                     # flat or edge-like window: no single answer
    u, v = np.linalg.solve(G, A.T @ b)
    return float(u), float(v)


def _window_fits(x: float, y: float, radius: int, shape: tuple[int, int]) -> bool:
    """True if the window stays one pixel inside the image (gradients are 0 on the border)."""
    h, w = shape
    return not (x - radius < 1 or y - radius < 1 or x + radius > w - 2 or y + radius > h - 2)


def one_step_flow(image0: np.ndarray, image1: np.ndarray, point, window_radius: int = 7,
                  grad0: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[float, float] | None:
    """A single Lucas-Kanade solve at one point, without iterating.

    ``grad0`` may carry precomputed ``(Ix, Iy)`` of ``image0`` so that many
    points share one gradient computation. Returns ``(u, v)``, or None if the
    window leaves the image or cannot be solved.
    """
    ix, iy = grad0 if grad0 is not None else spatial_gradients(image0)
    x, y = point
    if not _window_fits(x, y, window_radius, image0.shape):
        return None

    dx, dy = patch_grid(window_radius)
    xs, ys = x + dx, y + dy
    ix_w, _ = bilinear(ix, xs, ys)
    iy_w, _ = bilinear(iy, xs, ys)
    i0_w, _ = bilinear(image0, xs, ys)
    i1_w, _ = bilinear(image1, xs, ys)
    return lucas_kanade_update(ix_w, iy_w, i1_w - i0_w)


def track_point(image0: np.ndarray, image1: np.ndarray, point, window_radius: int = 7,
                max_iterations: int = 10, tolerance: float = 1e-3,
                grad0: tuple[np.ndarray, np.ndarray] | None = None,
                initial=None) -> tuple[np.ndarray, bool]:
    """Track one point from ``image0`` to ``image1`` with iterative Lucas-Kanade.

    The template window and its gradients are sampled once in ``image0``;
    each iteration samples ``image1`` at the current estimate and solves for
    the remaining motion, until the correction is below ``tolerance`` pixels.

    ``initial`` is an optional starting ``[u, v]`` (for example from a feature
    match) instead of ``(0, 0)``. Returns ``(new_point, ok)``; ``ok`` is False
    if the window leaves either image or the solve fails.
    """
    ix, iy = grad0 if grad0 is not None else spatial_gradients(image0)
    x, y = float(point[0]), float(point[1])
    u, v = (0.0, 0.0) if initial is None else (float(initial[0]), float(initial[1]))

    if not _window_fits(x, y, window_radius, image0.shape):
        return np.array([x + u, y + v]), False

    dx, dy = patch_grid(window_radius)
    xs, ys = x + dx, y + dy
    template, _ = bilinear(image0, xs, ys)
    ix_w, _ = bilinear(ix, xs, ys)
    iy_w, _ = bilinear(iy, xs, ys)

    for _ in range(max_iterations):
        # look at image1 where we currently think the window has moved to
        warped, inside = bilinear(image1, xs + u, ys + v)
        if not inside.all():
            return np.array([x + u, y + v]), False
        step = lucas_kanade_update(ix_w, iy_w, warped - template)
        if step is None:
            return np.array([x + u, y + v]), False
        u, v = u + step[0], v + step[1]
        if np.hypot(*step) < tolerance:  # the correction is tiny: we have arrived
            break
    return np.array([x + u, y + v]), True


def track_points(image0: np.ndarray, image1: np.ndarray, points, window_radius: int = 7,
                 max_iterations: int = 10, tolerance: float = 1e-3,
                 initial=None) -> tuple[np.ndarray, np.ndarray]:
    """Track many points with :func:`track_point`.

    ``initial`` is an optional ``(N, 2)`` array of starting ``[u, v]``, one per
    point. Returns ``(tracked, valid)``: the ``(N, 2)`` new positions and an
    ``(N,)`` boolean array that is False for failed tracks.

    ``valid`` only says the solve went through; a valid track can still be
    wrong (see the README), which is why the motion fit rejects outliers.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    grad0 = spatial_gradients(image0)          # once, shared by every point
    tracked = np.zeros((len(points), 2))
    valid = np.zeros(len(points), dtype=bool)
    for k, point in enumerate(points):
        start = None if initial is None else initial[k]
        tracked[k], valid[k] = track_point(image0, image1, point, window_radius, max_iterations,
                                           tolerance, grad0=grad0, initial=start)
    return tracked, valid
