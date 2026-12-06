"""The end-to-end pipeline: frames -> tracks -> camera motion -> flight."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from lunar_odometry.camera import Camera
from lunar_odometry.frames import FrameSequence
from lunar_odometry.similarity import Similarity, fit_similarity_robust
from lunar_odometry.trackers import Tracker, TrackerSettings, track_pair
from lunar_odometry.trajectory import Flight, reconstruct_flight

#: ``{(frame, next_frame): (points0, points1)}``
Tracks = dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class PairMotion:
    """Camera motion between two consecutive frames, with fit diagnostics."""
    frame: int
    next_frame: int
    tracks: int
    model: Similarity
    inlier_fraction: float
    median_residual: float     # pixels, over the inliers


def image_centre(shape: tuple[int, int]) -> np.ndarray:
    """``[cx, cy]`` of an image of ``shape`` (H, W)."""
    return np.array([(shape[1] - 1) / 2, (shape[0] - 1) / 2])


def track_sequence(sequence: FrameSequence, tracker: Tracker,
                   settings: TrackerSettings = TrackerSettings(),
                   first: int | None = None, last: int | None = None,
                   progress: Callable[[int, int, int], None] | None = None,
                   shared_points: dict[int, np.ndarray] | None = None) -> Tracks:
    """Track features across every consecutive frame pair.

    ``progress(done, total, tracks)`` is called after each pair.
    ``shared_points`` optionally fixes the features per frame, so different
    trackers can be compared on exactly the same points.
    """
    pairs = sequence.pairs(first, last)
    tracks: Tracks = {}
    following = sequence.load(pairs[0][0]) if pairs else None
    for done, (a, b) in enumerate(pairs, start=1):
        current, following = following, sequence.load(b)
        points = None if shared_points is None else shared_points[a]
        tracks[(a, b)] = track_pair(current, following, tracker, settings, points)
        if progress is not None:
            progress(done, len(pairs), len(tracks[(a, b)][0]))
    return tracks


def estimate_motion(tracks: Tracks, centre: np.ndarray) -> list[PairMotion]:
    """Robust similarity fit of every tracked pair, in frame order.

    Pairs with fewer than three tracks cannot be fitted and are skipped.
    """
    motion = []
    for (a, b), (points0, points1) in sorted(tracks.items()):
        if len(points0) < 3:
            continue
        fit = fit_similarity_robust(points0, points1, centre)
        motion.append(PairMotion(a, b, len(points0), fit.model, float(fit.inliers.mean()),
                                 float(np.median(fit.residuals[fit.inliers]))))
    return motion


def fly(motion: list[PairMotion], camera: Camera, scale: float) -> Flight:
    """Integrate a list of pair motions into a :class:`Flight`."""
    frames = [m.frame for m in motion] + [motion[-1].next_frame]
    return reconstruct_flight(frames,
                              [m.model.zoom for m in motion],
                              [m.model.rotation for m in motion],
                              [m.model.shift for m in motion], camera, scale)


# ------------------------------------------------------------------------------- storage

def save_tracks(path: str | Path, tracks: Tracks, shape: tuple[int, int], scale: float) -> None:
    """Write tracks, plus the image shape and scale they refer to, to an ``.npz`` file."""
    arrays = {"shape": np.array(shape), "scale": np.array(scale)}
    for (a, b), (points0, points1) in tracks.items():
        arrays[f"pair_{a}_{b}"] = np.stack([points0, points1])
    np.savez_compressed(path, **arrays)


def load_tracks(path: str | Path) -> tuple[Tracks, tuple[int, int], float]:
    """Inverse of :func:`save_tracks`: ``(tracks, shape, scale)``."""
    with np.load(path) as data:
        tracks = {}
        for key in data.files:
            if key.startswith("pair_"):
                _, a, b = key.split("_")
                tracks[(int(a), int(b))] = (data[key][0], data[key][1])
        shape = tuple(int(v) for v in data["shape"])
        return dict(sorted(tracks.items())), shape, float(data["scale"])


def save_motion_csv(path: str | Path, motion: list[PairMotion]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "next_frame", "tracks", "zoom", "rotation_deg", "shift_x",
                         "shift_y", "inlier_fraction", "median_residual_px"])
        for m in motion:
            writer.writerow([m.frame, m.next_frame, m.tracks, m.model.zoom,
                             np.degrees(m.model.rotation), *m.model.shift, m.inlier_fraction,
                             m.median_residual])
