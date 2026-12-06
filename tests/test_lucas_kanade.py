import numpy as np
import pytest

from lunar_odometry.features import select_features
from lunar_odometry.lucas_kanade import (lucas_kanade_update, one_step_flow, track_point,
                                         track_points)
from lunar_odometry.sampling import shift_image


def test_update_solves_the_brightness_constancy_system():
    rng = np.random.default_rng(2)
    ix, iy = rng.normal(size=(2, 15, 15))
    u, v = 0.4, -0.7
    assert lucas_kanade_update(ix, iy, -(ix * u + iy * v)) == pytest.approx((u, v))


def test_update_rejects_windows_without_two_gradient_directions():
    ix = np.random.default_rng(3).normal(size=(15, 15))
    zero = np.zeros_like(ix)
    assert lucas_kanade_update(zero, zero, zero) is None            # flat
    assert lucas_kanade_update(ix, zero, ix) is None                # edge: aperture problem
    assert lucas_kanade_update(ix, 2 * ix, ix) is None              # parallel gradients


@pytest.fixture(scope="module")
def points(texture):
    selected = select_features(texture, max_points=40, min_distance=12)
    inner = (selected > 30).all(axis=1) & (selected[:, 0] < 170) & (selected[:, 1] < 130)
    return selected[inner]


def test_one_step_is_accurate_for_sub_pixel_motion(texture, points):
    moved = shift_image(texture, 0.3, -0.2)
    flows = np.array([one_step_flow(texture, moved, p) for p in points])
    assert np.abs(flows - [0.3, -0.2]).max() < 0.05


def test_one_step_underestimates_large_motion(texture, points):
    flows = np.array([one_step_flow(texture, shift_image(texture, 4.0, 0.0), p) for p in points])
    assert np.median(np.hypot(*flows.T)) < 2.0


def test_iterating_recovers_motion_one_step_cannot(texture, points):
    moved = shift_image(texture, 2.0, -1.5)
    tracked, valid = track_points(texture, moved, points)
    assert valid.all()
    assert np.abs(tracked - points - [2.0, -1.5]).max() < 0.05


def test_initial_guess_extends_the_reach(texture, points):
    moved = shift_image(texture, 14.0, 9.0)
    from_zero, _ = track_points(texture, moved, points)
    guess = np.tile([13.0, 10.0], (len(points), 1))
    guided, valid = track_points(texture, moved, points, initial=guess)
    assert np.median(np.linalg.norm(from_zero - points - [14.0, 9.0], axis=1)) > 5
    assert valid.all()
    assert np.abs(guided - points - [14.0, 9.0]).max() < 0.05


def test_windows_leaving_either_image_fail(texture):
    moved = shift_image(texture, 1.0, 0.0)
    _, ok = track_point(texture, moved, (3.0, 50.0))                 # template off the edge
    assert not ok
    assert one_step_flow(texture, moved, (3.0, 50.0)) is None
    _, ok = track_point(texture, moved, (100.0, 80.0), initial=(150.0, 0.0))
    assert not ok


def test_track_points_handles_an_empty_set(texture):
    tracked, valid = track_points(texture, texture, np.zeros((0, 2)))
    assert tracked.shape == (0, 2) and valid.shape == (0,)
