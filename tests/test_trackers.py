import numpy as np
import pytest

from lunar_odometry.features import select_features
from lunar_odometry.sampling import shift_image
from lunar_odometry.trackers import (TRACKERS, SiftGuidedTracker, flow_prior, make_tracker,
                                     patch_error, track_guided, track_pair)

SHIFT = np.array([14.0, 9.0])


@pytest.fixture(scope="module")
def scene(texture):
    selected = select_features(texture, max_points=40, min_distance=12)
    inner = (selected > 30).all(axis=1) & (selected[:, 0] < 150) & (selected[:, 1] < 110)
    return texture, shift_image(texture, *SHIFT), selected[inner]


def test_flow_prior_takes_the_local_median():
    source = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [50.0, 50.0], [51.0, 50.0], [50.0, 51.0]])
    flow = np.array([[2.0, 0.0], [2.0, 0.0], [99.0, 99.0], [0.0, -3.0], [0.0, -3.0], [0.0, -3.0]])
    prior = flow_prior(np.array([[0.5, 0.5], [50.5, 50.5]]), source, source + flow, neighbours=3)
    np.testing.assert_allclose(prior, [[2.0, 0.0], [0.0, -3.0]])
    assert not flow_prior(np.ones((3, 2)), np.zeros((0, 2)), np.zeros((0, 2))).any()


def test_patch_error_is_zero_for_the_true_match(scene):
    image0, image1, points = scene
    assert patch_error(image0, image1, points, points + SHIFT).max() < 1e-12
    assert patch_error(image0, image1, points, points).min() > 1e-5
    assert patch_error(image0, image1, np.array([[2.0, 2.0]]), np.array([[20.0, 20.0]]))[0] == np.inf


def test_guided_tracking_follows_motion_plain_tracking_loses(scene):
    image0, image1, points = scene
    plain, _ = make_tracker("iterative")(image0, image1, points)
    exact = (points, points + SHIFT + [0.6, -0.4])                    # matches a little off
    guided, valid = track_guided(image0, image1, points, exact)
    assert np.median(np.linalg.norm(plain - points - SHIFT, axis=1)) > 5
    assert valid.all()
    assert np.abs(guided - points - SHIFT).max() < 0.05


def test_guided_tracking_falls_back_when_matches_mislead(texture):
    points = select_features(texture, max_points=20, min_distance=15)
    points = points[(points > 30).all(axis=1) & (points[:, 0] < 170) & (points[:, 1] < 130)]
    moved = shift_image(texture, 0.5, 0.25)
    misleading = (points, points + [9.0, -9.0])
    tracked, valid = track_guided(texture, moved, points, misleading)
    assert np.abs(tracked[valid] - points[valid] - [0.5, 0.25]).max() < 0.05


def test_every_tracker_agrees_on_small_motion(texture):
    points = select_features(texture, max_points=20, min_distance=15)
    moved = shift_image(texture, 0.4, -0.3)
    for name in TRACKERS:
        before, after = track_pair(texture, moved, make_tracker(name), points=points)
        assert len(before) > 10
        assert np.abs(np.median(after - before, axis=0) - [0.4, -0.3]).max() < 0.05, name


def test_sift_tracker_recovers_large_motion_end_to_end(scene):
    image0, image1, points = scene
    tracked, valid = make_tracker("sift-guided")(image0, image1, points)
    assert valid.mean() > 0.9
    assert np.abs(tracked[valid] - points[valid] - SHIFT).max() < 0.1


def test_sift_tracker_reuses_features_of_the_shared_frame(scene, monkeypatch):
    image0, image1, points = scene
    calls = []
    from lunar_odometry import sift
    original = sift.extract
    monkeypatch.setattr(sift, "extract", lambda image, config: calls.append(1) or original(image, config))
    tracker = SiftGuidedTracker()
    tracker(image0, image1, points)
    tracker(image1, image0, points)
    assert len(calls) == 3                                            # not 4: image1 was cached


def test_track_pair_drops_failed_tracks(texture):
    def half_fail(image0, image1, points):
        return points + 1.0, np.arange(len(points)) % 2 == 0
    before, after = track_pair(texture, texture, half_fail)
    assert len(before) == len(after) == 100
    np.testing.assert_allclose(after - before, 1.0)


def test_unknown_tracker_name():
    with pytest.raises(ValueError, match="unknown tracker"):
        make_tracker("pyramidal")
