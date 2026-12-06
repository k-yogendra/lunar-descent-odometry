"""From per-frame camera motion to a metric 3D trajectory.

World frame: right-handed, fixed to the first image, the lander starting
above the origin.

            Z (altitude, up, toward the camera)
            |    Y (toward the top of the first image)
            |   /
            |  /
            +-----------> X (to the right of the first image)

Image ``y`` points down, world ``Y`` points up. With heading ``psi`` (the
accumulated image rotation), a ground point ``G`` appears at image position
``x = (f / Z) D R(-psi) (G - C)`` for a camera at ``C``, ``D = diag(1, -1)``.
Differencing two frames gives the similarity of ``similarity.py`` with

    zoom   s_k = Z_k / Z_k+1
    shift  t_k = -(f / Z_k+1) D R(-psi_k+1) (C_k+1 - C_k)

so altitudes follow from chaining the zooms, and horizontal travel from
inverting the second line. In complex form, ``D`` is conjugation and
``R(psi)`` is multiplication by ``e^(i psi)``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lunar_odometry.camera import Camera


def relative_altitudes(zooms: np.ndarray) -> np.ndarray:
    """Altitude of every frame as a multiple of the first: ``Z_k+1 = Z_k / s_k``."""
    return np.concatenate([[1.0], 1.0 / np.cumprod(np.asarray(zooms, dtype=float))])


def frame_intervals(zooms: np.ndarray, window: int = 9, min_rate: float = 0.005) -> np.ndarray:
    """How many nominal frame intervals each step actually spans.

    Frame timing is not always regular. A step that spans two intervals
    shows twice the zoom rate (log zoom) of its neighbours, so each step's log
    zoom is divided by the median log zoom of the surrounding ``window`` and
    rounded.
    Where the lander is nearly hovering (median below ``min_rate``) the ratio
    is meaningless and the step counts as one interval.
    """
    rate = np.log(np.asarray(zooms, dtype=float))
    half = window // 2
    padded = np.pad(rate, half, constant_values=np.nan)
    around = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1).copy()
    around[:, half] = np.nan                               # a step is not its own neighbour
    typical = np.nanmedian(around, axis=1) if len(rate) > 1 else np.zeros(len(rate))
    judged = typical >= min_rate
    multiples = np.ones(len(rate), dtype=int)
    multiples[judged] = np.maximum(1, np.rint(rate[judged] / typical[judged])).astype(int)
    return multiples


def ground_displacements(shifts: np.ndarray, rotations: np.ndarray, altitudes: np.ndarray,
                         focal_length: float) -> np.ndarray:
    """Horizontal travel ``[dX, dY]`` of the lander during every step, in altitude units.

    ``shifts`` (N, 2) px, ``rotations`` (N,) rad, ``altitudes`` (N + 1,),
    ``focal_length`` in pixels at the scale of the shifts.
    """
    shifts = np.asarray(shifts, dtype=float).reshape(-1, 2)
    heading = np.cumsum(np.asarray(rotations, dtype=float))             # psi_1 .. psi_N
    flipped = shifts[:, 0] - 1j * shifts[:, 1]                          # D t
    step = -(np.asarray(altitudes, dtype=float)[1:] / focal_length) * np.exp(1j * heading) * flipped
    return np.stack([step.real, step.imag], axis=1)


@dataclass
class Flight:
    """A reconstructed descent. ``N`` steps connect ``N + 1`` frames."""
    frames: np.ndarray             # (N + 1,) frame numbers
    times: np.ndarray              # (N + 1,) seconds (or frame intervals) from the first frame
    positions: np.ndarray          # (N + 1, 3) [X, Y, Z]
    velocities: np.ndarray         # (N, 3) [vX, vY, vZ] per step; vZ < 0 while descending
    time_to_contact: np.ndarray    # (N,) Z / -vZ at the end of each step; inf when not descending
    intervals: np.ndarray          # (N,) frame intervals spanned by each step
    length_unit: str               # "m", or "relative" without an altitude anchor
    time_unit: str                 # "s", or "frames" without a frame interval
    has_ground_track: bool         # False without a focal length: X and Y are then 0

    @property
    def altitude(self) -> np.ndarray:
        return self.positions[:, 2]

    def summary(self) -> dict:
        """Headline numbers of the flight."""
        travel = self.positions[-1, :2] - self.positions[0, :2]
        return {
            "frames": [int(self.frames[0]), int(self.frames[-1])],
            "length_unit": self.length_unit,
            "time_unit": self.time_unit,
            "start_altitude": float(self.altitude[0]),
            "end_altitude": float(self.altitude[-1]),
            "duration": float(self.times[-1]),
            "horizontal_travel": float(np.hypot(*travel)),
            "max_descent_speed": float(np.max(-self.velocities[:, 2])),
            "long_interval_steps": int(np.sum(self.intervals > 1)),
        }

    def save_csv(self, path: str | Path) -> None:
        """One row per frame; velocity and time-to-contact refer to the step into that frame."""
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "time", "X", "Y", "Z", "vX", "vY", "vZ", "time_to_contact"])
            for k, frame in enumerate(self.frames):
                step = [""] * 4 if k == 0 else [*self.velocities[k - 1], self.time_to_contact[k - 1]]
                writer.writerow([int(frame), self.times[k], *self.positions[k], *step])


def reconstruct_flight(frames, zooms, rotations, shifts, camera: Camera = Camera(),
                       scale: float = 1.0) -> Flight:
    """Integrate per-step camera motion into a trajectory.

    ``frames`` (N + 1,) frame numbers; ``zooms`` (N,), ``rotations`` (N,) rad
    and ``shifts`` (N, 2) px describe the step from each frame to the next,
    measured on images resized by ``scale``.
    """
    frames = np.asarray(frames)
    altitude = relative_altitudes(zooms)
    length_unit = "relative"
    if camera.anchor_altitude_m is not None and camera.anchor_frame in frames:
        anchor = int(np.flatnonzero(frames == camera.anchor_frame)[0])
        altitude = altitude * (camera.anchor_altitude_m / altitude[anchor])
        length_unit = "m"

    intervals = frame_intervals(zooms)
    times = np.concatenate([[0.0], np.cumsum(intervals * (camera.frame_interval_s or 1.0))])
    time_unit = "s" if camera.frame_interval_s else "frames"

    focal = camera.focal_at(scale)
    horizontal = np.zeros((len(altitude), 2))
    if focal:
        horizontal[1:] = np.cumsum(ground_displacements(shifts, rotations, altitude, focal), axis=0)
    positions = np.column_stack([horizontal, altitude])

    elapsed = np.diff(times)
    velocities = np.diff(positions, axis=0) / elapsed[:, None]
    descent_rate = -velocities[:, 2]
    time_to_contact = np.full(len(descent_rate), np.inf)
    descending = descent_rate > 0
    time_to_contact[descending] = altitude[1:][descending] / descent_rate[descending]

    return Flight(frames, times, positions, velocities, time_to_contact, intervals,
                  length_unit, time_unit, bool(focal))
