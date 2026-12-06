"""SIFT keypoints, descriptors and matching, vectorised in NumPy.

Lucas-Kanade refines a motion estimate but cannot find a large one: it only
converges from a starting point within a couple of pixels of the answer.
SIFT (Lowe, IJCV 2004) has the opposite profile: its matches are coarse but
indifferent to how far a point moved or how much the image zoomed. The
tracker uses SIFT matches as the starting point and Lucas-Kanade to finish.

The implementation follows Lowe's stages (difference-of-Gaussians scale
space, sub-pixel extrema, orientation assignment, 4x4x8 gradient histograms)
but processes all keypoints of a pyramid level in one batch: orientations
and descriptors are computed from a fixed, scale- and rotation-normalised
grid of bilinear samples per keypoint rather than a Python loop over pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lunar_odometry.gradients import spatial_gradients
from lunar_odometry.sampling import bilinear

TWO_PI = 2.0 * np.pi
_CAMERA_BLUR = 0.5            # blur assumed to be already present in the input image
_ORIENTATION_BINS = 36
_GRID = 4                     # descriptor cells per side
_ANGLE_BINS = 8               # orientation bins per descriptor cell
_SAMPLES_PER_CELL = 4         # descriptor sampling density along one cell side


@dataclass(frozen=True)
class SiftConfig:
    """Detector and matcher settings.

    ``contrast`` is well below Lowe's 0.03-0.04: the lunar surface is a
    low-contrast, self-similar texture and the stricter value leaves too few
    keypoints in the smooth regolith between craters.
    """
    sigma: float = 1.6                # blur of the first level of every octave
    levels: int = 3                   # keypoint-bearing levels per octave
    contrast: float = 0.01            # minimum |DoG| is contrast / levels (images in [0, 1])
    edge_ratio: float = 10.0          # reject principal-curvature ratios above this (edges)
    max_keypoints: int = 2000
    match_ratio: float = 0.8          # Lowe's nearest / second-nearest distance ratio


@dataclass(frozen=True)
class SiftFeatures:
    """Keypoints of one image: ``points`` (N, 2) ``[x, y]`` and unit ``descriptors`` (N, 128)."""
    points: np.ndarray
    descriptors: np.ndarray

    def __len__(self) -> int:
        return len(self.points)


# --------------------------------------------------------------------------- scale space

def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur with replicated borders."""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    taps /= taps.sum()
    view = np.lib.stride_tricks.sliding_window_view
    rows = view(np.pad(image, ((0, 0), (radius, radius)), mode="edge"), len(taps), axis=1) @ taps
    return view(np.pad(rows, ((radius, radius), (0, 0)), mode="edge"), len(taps), axis=0) @ taps


def scale_space(image: np.ndarray, config: SiftConfig) -> list[np.ndarray]:
    """Gaussian pyramid: one ``(levels + 3, h, w)`` stack per octave.

    Level ``i`` of an octave has blur ``sigma * 2^(i / levels)`` in that
    octave's pixels; each octave starts from the previous one's level
    ``levels`` (twice the base blur) at half the resolution.
    """
    n = config.levels
    sigmas = config.sigma * 2.0 ** (np.arange(n + 3) / n)
    increments = np.sqrt(sigmas[1:] ** 2 - sigmas[:-1] ** 2)
    base = gaussian_blur(np.asarray(image, dtype=np.float64),
                         np.sqrt(max(config.sigma ** 2 - _CAMERA_BLUR ** 2, 1e-4)))
    octaves = max(1, int(np.log2(min(base.shape))) - 3)
    pyramid = []
    for _ in range(octaves):
        stack = [base]
        for extra in increments:
            stack.append(gaussian_blur(stack[-1], extra))
        pyramid.append(np.stack(stack))
        base = stack[n][::2, ::2]
    return pyramid


# --------------------------------------------------------------------------- keypoints

def _neighbourhood_extreme(volume: np.ndarray, pick) -> np.ndarray:
    """Max (or min) over every 3x3x3 neighbourhood; the filter is separable."""
    for axis in range(3):
        a = np.moveaxis(volume, axis, 0)
        volume = np.moveaxis(pick(pick(a[:-2], a[1:-1]), a[2:]), 0, axis)
    return volume


def _taylor_terms(dog: np.ndarray, s, y, x):
    """Value, gradient and Hessian of the DoG volume at integer samples ``(s, y, x)``."""
    d = dog
    centre = d[s, y, x]
    gradient = 0.5 * np.stack([d[s, y, x + 1] - d[s, y, x - 1],
                               d[s, y + 1, x] - d[s, y - 1, x],
                               d[s + 1, y, x] - d[s - 1, y, x]], axis=-1)
    hxx = d[s, y, x + 1] - 2 * centre + d[s, y, x - 1]
    hyy = d[s, y + 1, x] - 2 * centre + d[s, y - 1, x]
    hss = d[s + 1, y, x] - 2 * centre + d[s - 1, y, x]
    hxy = 0.25 * (d[s, y + 1, x + 1] - d[s, y + 1, x - 1] - d[s, y - 1, x + 1] + d[s, y - 1, x - 1])
    hxs = 0.25 * (d[s + 1, y, x + 1] - d[s + 1, y, x - 1] - d[s - 1, y, x + 1] + d[s - 1, y, x - 1])
    hys = 0.25 * (d[s + 1, y + 1, x] - d[s + 1, y - 1, x] - d[s - 1, y + 1, x] + d[s - 1, y - 1, x])
    hessian = np.stack([np.stack([hxx, hxy, hxs], -1),
                        np.stack([hxy, hyy, hys], -1),
                        np.stack([hxs, hys, hss], -1)], -2)
    return centre, gradient, hessian


def _localise(dog: np.ndarray, config: SiftConfig):
    """Sub-pixel DoG extrema of one octave.

    Returns ``(index, level, x, y, strength)``: the integer DoG level each
    keypoint was found on, then its fractional level and position.
    Each candidate is fitted with a 3D quadratic; if the fitted peak lies
    closer to a neighbouring sample the fit is repeated there. Low-contrast
    and edge-like responses are discarded.
    """
    threshold = config.contrast / config.levels
    centre = dog[1:-1, 1:-1, 1:-1]
    peak = ((centre >= _neighbourhood_extreme(dog, np.maximum))
            | (centre <= _neighbourhood_extreme(dog, np.minimum)))
    s, y, x = (index + 1 for index in np.nonzero(peak & (np.abs(centre) > 0.5 * threshold)))
    if len(s) == 0:
        return (np.zeros(0, dtype=int),) + (np.zeros(0),) * 4
    limits = np.array(dog.shape) - 2

    for attempt in range(4):
        value, gradient, hessian = _taylor_terms(dog, s, y, x)
        regular = np.abs(np.linalg.det(hessian)) > 1e-14
        hessian[~regular] = np.eye(3)
        offset = -np.linalg.solve(hessian, gradient[..., None])[..., 0]     # (dx, dy, ds)
        if attempt == 3:
            break
        hop = np.where(np.abs(offset) > 0.5, np.sign(offset), 0).astype(int)
        x2, y2, s2 = x + hop[:, 0], y + hop[:, 1], s + hop[:, 2]
        moved = (regular & hop.any(axis=1)
                 & (s2 >= 1) & (s2 <= limits[0]) & (y2 >= 1) & (y2 <= limits[1])
                 & (x2 >= 1) & (x2 <= limits[2]))
        if not moved.any():
            break
        x, y, s = np.where(moved, x2, x), np.where(moved, y2, y), np.where(moved, s2, s)

    settled = regular & (np.abs(offset) <= 0.5).all(axis=1)
    contrast = value + 0.5 * np.einsum("ij,ij->i", gradient, offset)
    hxx, hyy, hxy = hessian[:, 0, 0], hessian[:, 1, 1], hessian[:, 0, 1]
    trace, det = hxx + hyy, hxx * hyy - hxy ** 2
    r = config.edge_ratio
    keep = (settled & (np.abs(contrast) >= threshold) & (det > 0)
            & (trace ** 2 * r < (r + 1) ** 2 * det))

    # Relocation can send two neighbouring candidates to the same sample.
    _, first = np.unique(np.stack([s, y, x], axis=1), axis=0, return_index=True)
    unique = np.zeros(len(s), dtype=bool)
    unique[first] = True
    keep &= unique
    return (s[keep], (s + offset[:, 2])[keep], (x + offset[:, 0])[keep],
            (y + offset[:, 1])[keep], np.abs(contrast)[keep])


# --------------------------------------------------------------------------- orientation

def _gradient_samples(level: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Bilinear samples of the level's gradient: ``(gx, gy, inside)``."""
    ix, iy = spatial_gradients(level)
    gx, inside = bilinear(ix, x, y)
    gy, _ = bilinear(iy, x, y)
    return gx, gy, inside


def _orientations(level: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: np.ndarray):
    """Dominant gradient directions of ``K`` keypoints on one pyramid level.

    Returns ``(which, angle)``: a keypoint index and an angle in radians per
    detected direction. A keypoint with several strong directions appears
    once for each, which makes its matching robust to the ambiguity.
    """
    reach = np.arange(-6, 7) * 0.75                      # sample offsets in units of sigma
    u, v = (a.ravel() for a in np.meshgrid(reach, reach))
    falloff = np.exp(-(u ** 2 + v ** 2) / (2 * 1.5 ** 2)) * (np.hypot(u, v) <= 4.5)
    gx, gy, inside = _gradient_samples(level, x[:, None] + sigma[:, None] * u,
                                       y[:, None] + sigma[:, None] * v)
    weight = np.hypot(gx, gy) * falloff * inside

    # Soft-assign every sample to its two nearest orientation bins.
    position = (np.arctan2(gy, gx) % TWO_PI) * (_ORIENTATION_BINS / TWO_PI) - 0.5
    lower = np.floor(position).astype(int)
    upper_share = position - lower
    row = np.arange(len(x))[:, None] * _ORIENTATION_BINS
    histogram = np.zeros(len(x) * _ORIENTATION_BINS)
    for bins, share in ((lower, 1 - upper_share), (lower + 1, upper_share)):
        histogram += np.bincount((row + bins % _ORIENTATION_BINS).ravel(),
                                 weights=(weight * share).ravel(), minlength=len(histogram))
    histogram = histogram.reshape(len(x), _ORIENTATION_BINS)
    for _ in range(2):                                    # circular [1, 2, 1] / 4 smoothing
        histogram = 0.25 * (np.roll(histogram, 1, axis=1) + np.roll(histogram, -1, axis=1)) \
                    + 0.5 * histogram

    before, after = np.roll(histogram, 1, axis=1), np.roll(histogram, -1, axis=1)
    strong = ((histogram > before) & (histogram > after)
              & (histogram >= 0.8 * histogram.max(axis=1, keepdims=True)))
    which, peak = np.nonzero(strong)
    a, b, c = before[which, peak], histogram[which, peak], after[which, peak]
    vertex = 0.5 * (a - c) / (a - 2 * b + c)              # parabola through the three bins
    return which, ((peak + 0.5 + vertex) * (TWO_PI / _ORIENTATION_BINS)) % TWO_PI


# --------------------------------------------------------------------------- descriptors

def _descriptor_layout():
    """Sample positions of the normalised descriptor patch and their spatial bin weights.

    The patch spans the 4x4 cells plus half a cell of margin, in cell units,
    with the keypoint at the origin. Because the layout is identical for
    every keypoint, the split of each sample between its 2x2 nearest cells
    is computed once.
    """
    half = (_GRID + 1) / 2
    ticks = (np.arange(int(2 * half * _SAMPLES_PER_CELL)) + 0.5) / _SAMPLES_PER_CELL - half
    u, v = (a.ravel() for a in np.meshgrid(ticks, ticks))
    falloff = np.exp(-(u ** 2 + v ** 2) / (2 * (_GRID / 2) ** 2))
    col, row = u + _GRID / 2 - 0.5, v + _GRID / 2 - 0.5   # cell centres at 0 .. GRID - 1
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    cells, shares = [], []
    for dr in (0, 1):
        for dc in (0, 1):
            r, c = r0 + dr, c0 + dc
            share = np.abs(1 - dr - (row - r0)) * np.abs(1 - dc - (col - c0))
            inside = (r >= 0) & (r < _GRID) & (c >= 0) & (c < _GRID)
            cells.append(np.where(inside, r * _GRID + c, 0))
            shares.append(np.where(inside, share, 0.0) * falloff)
    return u, v, np.array(cells), np.array(shares)


_PATCH_U, _PATCH_V, _PATCH_CELLS, _PATCH_SHARES = _descriptor_layout()


def _describe(level: np.ndarray, x: np.ndarray, y: np.ndarray, sigma: np.ndarray,
              angle: np.ndarray) -> np.ndarray:
    """128-D descriptors of ``K`` oriented keypoints on one pyramid level: ``(K, 128)``.

    Rows of zeros mark keypoints whose patch has no gradient at all.
    """
    cell = 3.0 * sigma[:, None]                           # cell width in pixels
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    gx, gy, inside = _gradient_samples(
        level, x[:, None] + cell * (cos * _PATCH_U - sin * _PATCH_V),
        y[:, None] + cell * (sin * _PATCH_U + cos * _PATCH_V))
    magnitude = np.hypot(gx, gy) * inside
    position = ((np.arctan2(gy, gx) - angle[:, None]) % TWO_PI) * (_ANGLE_BINS / TWO_PI)
    lower = np.floor(position).astype(int)
    upper_share = position - lower

    size = _GRID * _GRID * _ANGLE_BINS
    row = np.arange(len(x))[:, None] * size
    histogram = np.zeros(len(x) * size)
    for cells, spatial in zip(_PATCH_CELLS, _PATCH_SHARES):
        for bins, share in ((lower, 1 - upper_share), (lower + 1, upper_share)):
            histogram += np.bincount((row + cells * _ANGLE_BINS + bins % _ANGLE_BINS).ravel(),
                                     weights=(magnitude * spatial * share).ravel(),
                                     minlength=len(histogram))
    histogram = histogram.reshape(len(x), size)

    def unit(vectors):
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    # Normalise, clip strong gradients (robustness to lighting), normalise again.
    return unit(np.minimum(unit(histogram), 0.2))


def extract(image: np.ndarray, config: SiftConfig = SiftConfig()) -> SiftFeatures:
    """Detect and describe the SIFT keypoints of a grayscale image."""
    pyramid = scale_space(image, config)
    found = []
    for octave, stack in enumerate(pyramid):
        index, level, x, y, strength = _localise(np.diff(stack, axis=0), config)
        found.append(np.stack([np.full(len(x), octave), index, level, x, y, strength], axis=1))
    found = np.concatenate(found)
    found = found[np.argsort(-found[:, 5])[:config.max_keypoints]]

    points, descriptors = [], []
    for octave, stack in enumerate(pyramid):
        for index in range(1, config.levels + 1):
            group = found[(found[:, 0] == octave) & (found[:, 1] == index)]
            if len(group) == 0:
                continue
            x, y = group[:, 3], group[:, 4]
            sigma = config.sigma * 2.0 ** (group[:, 2] / config.levels)
            which, angle = _orientations(stack[index], x, y, sigma)
            vectors = _describe(stack[index], x[which], y[which], sigma[which], angle)
            textured = vectors.any(axis=1)
            points.append(np.stack([x[which], y[which]], axis=1)[textured] * 2.0 ** octave)
            descriptors.append(vectors[textured])
    if not points:
        return SiftFeatures(np.zeros((0, 2)), np.zeros((0, _GRID * _GRID * _ANGLE_BINS)))
    return SiftFeatures(np.concatenate(points), np.concatenate(descriptors))


# --------------------------------------------------------------------------- matching

def match_descriptors(descriptors0: np.ndarray, descriptors1: np.ndarray, ratio: float = 0.8,
                      cross_check: bool = True) -> np.ndarray:
    """Index pairs ``(i, j)`` of matching unit descriptors, shape ``(K, 2)``.

    A match must pass Lowe's ratio test (nearest neighbour clearly closer
    than the second nearest) and, with ``cross_check``, be mutual.
    """
    if len(descriptors0) == 0 or len(descriptors1) < 2:
        return np.zeros((0, 2), dtype=int)
    similarity = descriptors0 @ descriptors1.T            # cosine; distance^2 = 2 - 2 * cosine
    rows = np.arange(len(descriptors0))
    best = similarity.argmax(axis=1)
    runner_up = np.partition(similarity, -2, axis=1)[:, -2]
    nearest = np.sqrt(np.maximum(2 - 2 * similarity[rows, best], 0))
    second = np.sqrt(np.maximum(2 - 2 * runner_up, 0))
    keep = nearest < ratio * second
    if cross_check:
        keep &= similarity.argmax(axis=0)[best] == rows
    return np.stack([rows[keep], best[keep]], axis=1)


def match(features0: SiftFeatures, features1: SiftFeatures,
          ratio: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Matched point pairs ``(points0, points1)``, each ``(K, 2)``.

    A minority of matches is wrong; downstream code is expected to be robust
    to them (the tracker takes local medians, the motion fit rejects outliers).
    """
    pairs = match_descriptors(features0.descriptors, features1.descriptors, ratio)
    return features0.points[pairs[:, 0]], features1.points[pairs[:, 1]]
