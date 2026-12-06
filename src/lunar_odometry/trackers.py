"""The three point trackers the pipeline can run, behind one interface.

A tracker is any callable ``(image0, image1, points) -> (tracked, valid)``.

    one-step      a single Lucas-Kanade solve per point
    iterative     Lucas-Kanade iterated to convergence from zero motion
    sift-guided   Lucas-Kanade iterated from a SIFT-derived starting guess

They share every setting, so comparing them isolates one question: how far
can the motion be before the tracker loses it?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from lunar_odometry import sift
from lunar_odometry.features import select_features
from lunar_odometry.lucas_kanade import track_points
from lunar_odometry.sampling import bilinear, patch_grid

Tracker = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

TRACKERS = ("one-step", "iterative", "sift-guided")


@dataclass(frozen=True)
class TrackerSettings:
    max_points: int = 200         # features selected per frame
    feature_radius: int = 3       # window of the trackability score
    min_distance: float = 10      # spacing between selected features (px)
    window_radius: int = 7        # Lucas-Kanade window (15 x 15 px)
    max_iterations: int = 10


def flow_prior(points: np.ndarray, source: np.ndarray, target: np.ndarray,
               neighbours: int = 8) -> np.ndarray:
    """A starting flow for each point: the median motion of its nearest matches.

    ``source``/``target`` are matched points in the two images. The median
    over the ``neighbours`` closest matches shrugs off the occasional wrong
    match. Returns ``(N, 2)``; zeros when there are no matches.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(source) == 0:
        return np.zeros_like(points)
    k = min(neighbours, len(source))
    distance = np.linalg.norm(points[:, None, :] - source[None, :, :], axis=2)
    nearest = np.argpartition(distance, k - 1, axis=1)[:, :k]
    return np.median((target - source)[nearest], axis=1)


def patch_error(image0: np.ndarray, image1: np.ndarray, points0: np.ndarray,
                points1: np.ndarray, radius: int = 7) -> np.ndarray:
    """Mean squared brightness difference between corresponding windows.

    Returns ``(N,)``, with ``inf`` where either window leaves its image.
    """
    dx, dy = patch_grid(radius)
    a, inside_a = bilinear(image0, points0[:, 0, None, None] + dx, points0[:, 1, None, None] + dy)
    b, inside_b = bilinear(image1, points1[:, 0, None, None] + dx, points1[:, 1, None, None] + dy)
    complete = inside_a.all(axis=(1, 2)) & inside_b.all(axis=(1, 2))
    return np.where(complete, ((a - b) ** 2).mean(axis=(1, 2)), np.inf)


def track_guided(image0: np.ndarray, image1: np.ndarray, points: np.ndarray,
                 matches: tuple[np.ndarray, np.ndarray], window_radius: int = 7,
                 max_iterations: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Lucas-Kanade started from feature matches, with a safety net.

    Every point is tracked twice, from zero motion and from its
    :func:`flow_prior`. The zero-start result wins only when both runs
    succeed and its window matches the template better; this protects points
    whose neighbouring matches are sparse or wrong. If the guided run fails
    the point is reported as failed rather than quietly falling back to a
    (probably wrong) small motion.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    prior = flow_prior(points, *matches)
    plain, plain_ok = track_points(image0, image1, points, window_radius, max_iterations)
    guided, guided_ok = track_points(image0, image1, points, window_radius, max_iterations,
                                     initial=prior)
    prefer_plain = (plain_ok & guided_ok
                    & (patch_error(image0, image1, points, plain, window_radius)
                       < patch_error(image0, image1, points, guided, window_radius)))
    return np.where(prefer_plain[:, None], plain, guided), guided_ok


class SiftGuidedTracker:
    """Callable tracker that seeds Lucas-Kanade with SIFT matches.

    In a frame sequence the second image of one pair is the first image of
    the next, so the features of the most recent ``image1`` are kept and
    reused when the same array comes back as ``image0``.
    """

    def __init__(self, settings: TrackerSettings = TrackerSettings(),
                 config: sift.SiftConfig = sift.SiftConfig()):
        self.settings = settings
        self.config = config
        self._last: tuple[np.ndarray, sift.SiftFeatures] | None = None

    def _features(self, image: np.ndarray) -> sift.SiftFeatures:
        if self._last is not None and self._last[0] is image:
            return self._last[1]
        return sift.extract(image, self.config)

    def __call__(self, image0, image1, points):
        features0 = self._features(image0)
        features1 = sift.extract(image1, self.config)
        self._last = (image1, features1)
        matches = sift.match(features0, features1, self.config.match_ratio)
        return track_guided(image0, image1, points, matches, self.settings.window_radius,
                            self.settings.max_iterations)


def make_tracker(name: str, settings: TrackerSettings = TrackerSettings()) -> Tracker:
    """Build one of :data:`TRACKERS` by name."""
    if name == "one-step":
        return lambda a, b, points: track_points(a, b, points, settings.window_radius,
                                                 max_iterations=1)
    if name == "iterative":
        return lambda a, b, points: track_points(a, b, points, settings.window_radius,
                                                 max_iterations=settings.max_iterations)
    if name == "sift-guided":
        return SiftGuidedTracker(settings)
    raise ValueError(f"unknown tracker {name!r}; choose from {', '.join(TRACKERS)}")


def track_pair(image0: np.ndarray, image1: np.ndarray, tracker: Tracker,
               settings: TrackerSettings = TrackerSettings(),
               points: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Select features in ``image0`` and follow them into ``image1``.

    Returns ``(points0, points1)`` with failed tracks removed: a failed track
    has no meaningful position and would only drag the motion fit off.
    """
    if points is None:
        points = select_features(image0, settings.max_points, settings.feature_radius,
                                 settings.min_distance)
    tracked, valid = tracker(image0, image1, points)
    return points[valid], tracked[valid]
