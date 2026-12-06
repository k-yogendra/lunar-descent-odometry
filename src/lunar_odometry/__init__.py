"""Monocular visual odometry for a lunar descent, in plain NumPy.

The package recovers a lander's altitude, velocity and 3D trajectory from the
images of a single nadir-pointing descent camera:

    features  ->  Lucas-Kanade tracking (seeded by SIFT)  ->  robust similarity
    fit per frame pair  ->  altitude / position / velocity in metres

Conventions used everywhere
    * images are float arrays of shape (H, W) with values in [0, 1], indexed
      ``image[y, x]``
    * points are ``(N, 2)`` float arrays of ``[x, y]`` in pixels
"""

from lunar_odometry.camera import Camera
from lunar_odometry.features import select_features
from lunar_odometry.frames import FrameSequence, load_gray
from lunar_odometry.lucas_kanade import one_step_flow, track_point, track_points
from lunar_odometry.pipeline import estimate_motion, track_sequence
from lunar_odometry.similarity import Similarity, fit_similarity, fit_similarity_robust
from lunar_odometry.trackers import TRACKERS, make_tracker
from lunar_odometry.trajectory import Flight, reconstruct_flight

__version__ = "1.0.0"

__all__ = [
    "Camera",
    "Flight",
    "FrameSequence",
    "Similarity",
    "TRACKERS",
    "estimate_motion",
    "fit_similarity",
    "fit_similarity_robust",
    "load_gray",
    "make_tracker",
    "one_step_flow",
    "reconstruct_flight",
    "select_features",
    "track_point",
    "track_points",
    "track_sequence",
]
