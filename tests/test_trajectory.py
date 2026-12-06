import numpy as np
import pytest

from lunar_odometry.camera import Camera
from lunar_odometry.similarity import fit_similarity
from lunar_odometry.trajectory import (frame_intervals, ground_displacements,
                                       reconstruct_flight, relative_altitudes)

FOCAL = 500.0


def test_relative_altitudes_chain_the_zooms():
    np.testing.assert_allclose(relative_altitudes([2.0, 1.25, 1.0]), [1.0, 0.5, 0.4, 0.4])


def test_long_intervals_show_up_as_doubled_zoom_rates():
    rates = np.full(30, 0.03)
    rates[[7, 19]] = 0.06
    intervals = frame_intervals(np.exp(rates))
    assert intervals.sum() == 32
    assert np.flatnonzero(intervals == 2).tolist() == [7, 19]


def test_hover_is_never_mistaken_for_long_intervals():
    rates = np.random.default_rng(7).normal(0.0, 0.002, 40)
    assert (frame_intervals(np.exp(rates)) == 1).all()


def simulate_descent(steps=25, seed=8):
    """A known camera path over flat ground, observed through a nadir pinhole camera.

    Returns the true ``positions`` (N + 1, 3) and the per-step similarity
    fitted to exact projections of random ground points.
    """
    rng = np.random.default_rng(seed)
    altitude = 800.0 * np.cumprod(np.r_[1.0, rng.uniform(0.955, 0.965, steps)])
    horizontal = np.cumsum(np.r_[[[0.0, 0.0]], rng.uniform(-6, 6, (steps, 2))], axis=0)
    heading = np.cumsum(np.r_[0.0, rng.uniform(-0.03, 0.03, steps)])
    ground = rng.uniform(-150, 150, (40, 2))

    def project(k):
        c, s = np.cos(-heading[k]), np.sin(-heading[k])
        local = (ground - horizontal[k]) @ np.array([[c, -s], [s, c]]).T
        return FOCAL / altitude[k] * local * [1.0, -1.0]               # image y points down

    models = [fit_similarity(project(k), project(k + 1), np.zeros(2)) for k in range(steps)]
    return np.c_[horizontal, altitude], models


def test_simulated_descent_is_recovered_exactly():
    positions, models = simulate_descent()
    camera = Camera(focal_length_px=FOCAL, frame_interval_s=0.5, anchor_frame=110,
                    anchor_altitude_m=float(positions[10, 2]))
    flight = reconstruct_flight(np.arange(100, 100 + len(positions)),
                                [m.zoom for m in models], [m.rotation for m in models],
                                [m.shift for m in models], camera)
    np.testing.assert_allclose(flight.positions, positions, atol=1e-6)
    assert (flight.length_unit, flight.time_unit, flight.has_ground_track) == ("m", "s", True)
    np.testing.assert_allclose(flight.times, 0.5 * np.arange(len(positions)))
    np.testing.assert_allclose(flight.velocities, np.diff(positions, axis=0) / 0.5, atol=1e-6)
    descent = -flight.velocities[:, 2]
    np.testing.assert_allclose(flight.time_to_contact, positions[1:, 2] / descent)


def test_missing_constants_leave_the_result_relative():
    flight = reconstruct_flight([5, 6, 7], [1.1, 0.9], [0.0, 0.0], [[2.0, 0.0], [0.0, 1.0]])
    assert (flight.length_unit, flight.time_unit, flight.has_ground_track) == ("relative", "frames", False)
    assert flight.altitude[0] == 1.0 and not flight.positions[:, :2].any()
    assert flight.time_to_contact[1] == np.inf                         # climbing in step 2
    assert flight.summary()["frames"] == [5, 7]


def test_image_shift_maps_to_opposite_ground_motion():
    # The ground sliding right and down in the image means the camera moved left and up-image.
    step = ground_displacements([[10.0, 5.0]], [0.0], [100.0, 100.0], FOCAL)
    np.testing.assert_allclose(step, [[-2.0, 1.0]])


def test_flight_csv_has_one_row_per_frame(tmp_path):
    positions, models = simulate_descent(steps=4)
    flight = reconstruct_flight(np.arange(5), [m.zoom for m in models],
                                [m.rotation for m in models], [m.shift for m in models],
                                Camera(focal_length_px=FOCAL))
    flight.save_csv(tmp_path / "flight.csv")
    rows = (tmp_path / "flight.csv").read_text().strip().splitlines()
    assert len(rows) == 6 and rows[0].startswith("frame,time,X,Y,Z")
    assert rows[1].endswith(",,,,")


def test_camera_json_roundtrip(tmp_path):
    path = tmp_path / "camera.json"
    path.write_text('{"focal_length_px": 2080, "anchor_frame": 381, "note": "ignored"}')
    camera = Camera.from_json(path)
    assert camera.focal_at(0.25) == pytest.approx(520)
    assert camera.anchor_frame == 381 and camera.frame_interval_s is None
