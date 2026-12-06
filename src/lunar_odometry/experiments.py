"""Controlled experiments that characterise the trackers."""

from __future__ import annotations

import numpy as np

from lunar_odometry.features import select_features
from lunar_odometry.gradients import spatial_gradients
from lunar_odometry.lucas_kanade import one_step_flow, track_point
from lunar_odometry.sampling import shift_image
from lunar_odometry.trackers import TRACKERS, TrackerSettings, make_tracker


def convergence_sweep(image: np.ndarray, shifts=None, points: int = 60,
                      settings: TrackerSettings = TrackerSettings()) -> tuple[np.ndarray, dict]:
    """Flow error on synthetic shifts of known size.

    ``image`` is shifted horizontally by each value of ``shifts`` and the
    selected features are tracked into the shifted copy, so the true flow is
    known exactly. Returns ``(shifts, {tracker: mean error in px})`` for the
    one-step and iterative trackers; failed tracks are left out of the mean.
    """
    shifts = np.geomspace(0.1, 8.0, 12) if shifts is None else np.asarray(shifts, dtype=float)
    selected = select_features(image, points, settings.feature_radius, settings.min_distance)
    gradients = spatial_gradients(image)
    radius = settings.window_radius

    def one_step(moved, point):
        return one_step_flow(image, moved, point, radius, gradients)

    def iterative(moved, point):
        position, ok = track_point(image, moved, point, radius, settings.max_iterations,
                                   grad0=gradients)
        return tuple(position - point) if ok else None

    errors = {"one-step": [], "iterative": []}
    for shift in shifts:
        moved = shift_image(image, shift, 0.0)
        for name, estimate in (("one-step", one_step), ("iterative", iterative)):
            flows = [flow for flow in (estimate(moved, p) for p in selected) if flow is not None]
            missed = [np.hypot(u - shift, v) for u, v in flows]
            errors[name].append(float(np.mean(missed)) if missed else float("nan"))
    return shifts, {name: np.array(values) for name, values in errors.items()}


def compare_trackers_on_pair(image0: np.ndarray, image1: np.ndarray, points: int = 60,
                             settings: TrackerSettings = TrackerSettings()):
    """Run all three trackers on the same features of one frame pair.

    Returns ``(selected, results, statistics)``: the features, ``{tracker:
    (tracked, valid)}`` and per-tracker displacement statistics over the
    valid tracks.
    """
    selected = select_features(image0, points, settings.feature_radius, settings.min_distance)
    results, statistics = {}, {}
    for name in TRACKERS:
        tracked, valid = make_tracker(name, settings)(image0, image1, selected)
        moved = np.linalg.norm(tracked - selected, axis=1)[valid]
        results[name] = (tracked, valid)
        statistics[name] = {
            "mean_displacement_px": float(moved.mean()) if len(moved) else float("nan"),
            "median_displacement_px": float(np.median(moved)) if len(moved) else float("nan"),
            "lost_fraction": float(np.mean(~valid)),
        }
    return selected, results, statistics
