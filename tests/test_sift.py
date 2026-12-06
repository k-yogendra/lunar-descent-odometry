import numpy as np
import pytest

from conftest import warp_similarity
from lunar_odometry import sift
from lunar_odometry.pipeline import image_centre
from lunar_odometry.sampling import shift_image
from lunar_odometry.similarity import fit_similarity_robust


def test_blur_keeps_brightness_and_removes_detail(texture):
    blurred = sift.gaussian_blur(texture, 2.0)
    assert blurred.shape == texture.shape
    assert blurred.mean() == pytest.approx(texture.mean(), abs=5e-3)
    assert blurred.std() < texture.std()
    np.testing.assert_allclose(sift.gaussian_blur(np.full((9, 9), 0.3), 1.5), 0.3)


def test_scale_space_halves_each_octave(texture):
    pyramid = sift.scale_space(texture, sift.SiftConfig())
    assert pyramid[0].shape == (6, *texture.shape)
    assert pyramid[1].shape[1:] == (texture.shape[0] // 2, texture.shape[1] // 2)


@pytest.fixture(scope="module")
def features(texture):
    return sift.extract(texture)


def test_descriptors_are_unit_vectors(features):
    assert len(features) > 50
    assert features.descriptors.shape == (len(features), 128)
    np.testing.assert_allclose(np.linalg.norm(features.descriptors, axis=1), 1.0)
    assert (features.points >= 0).all()


def test_matching_recovers_a_large_translation(texture, features):
    shift = np.array([17.0, -11.0])
    moved = sift.extract(shift_image(texture, *shift))
    points0, points1 = sift.match(features, moved)
    assert len(points0) > 30
    assert np.abs(np.median(points1 - points0, axis=0) - shift).max() < 0.5


def test_matching_survives_zoom_and_rotation(texture, features):
    zoom, rotation, shift = 1.25, np.radians(20), (6.0, -4.0)
    warped = sift.extract(warp_similarity(texture, zoom, rotation, shift))
    points0, points1 = sift.match(features, warped)
    assert len(points0) > 20
    model = fit_similarity_robust(points0, points1, image_centre(texture.shape)).model
    assert model.zoom == pytest.approx(zoom, abs=0.02)
    assert model.rotation == pytest.approx(rotation, abs=0.02)
    assert model.shift == pytest.approx(shift, abs=1.0)


def test_ratio_test_drops_ambiguous_descriptors():
    eye = np.eye(4)
    ambiguous = np.array([[1.0, 1.0, 0.0, 0.0]]) / np.sqrt(2)
    pairs = sift.match_descriptors(np.vstack([eye[:2], ambiguous]), eye)
    assert pairs.tolist() == [[0, 0], [1, 1]]


def test_featureless_image_gives_no_keypoints():
    empty = sift.extract(np.full((64, 64), 0.5))
    assert len(empty) == 0 and empty.descriptors.shape == (0, 128)
    assert sift.match(empty, empty)[0].shape == (0, 2)
