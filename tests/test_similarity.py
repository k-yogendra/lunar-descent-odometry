import numpy as np
import pytest

from lunar_odometry.similarity import Similarity, fit_similarity, fit_similarity_robust

ORIGIN = np.array([100.0, 80.0])
TRUTH = Similarity(zoom=1.07, rotation=np.radians(-3.0), shift=(4.5, -2.25))


@pytest.fixture
def points():
    return np.random.default_rng(4).uniform(0, 200, size=(60, 2))


def test_apply_matches_the_matrix_form(points):
    c, s = np.cos(TRUTH.rotation), np.sin(TRUTH.rotation)
    expected = TRUTH.zoom * (points - ORIGIN) @ np.array([[c, -s], [s, c]]).T + TRUTH.shift + ORIGIN
    np.testing.assert_allclose(TRUTH.apply(points, ORIGIN), expected)


def test_exact_fit(points):
    model = fit_similarity(points, TRUTH.apply(points, ORIGIN), ORIGIN)
    assert model.zoom == pytest.approx(TRUTH.zoom)
    assert model.rotation == pytest.approx(TRUTH.rotation)
    assert model.shift == pytest.approx(TRUTH.shift)


def test_fit_agrees_with_generic_least_squares(points):
    noisy = TRUTH.apply(points, ORIGIN) + np.random.default_rng(5).normal(0, 0.5, points.shape)
    a, b = points - ORIGIN, noisy - ORIGIN
    design = np.zeros((2 * len(a), 4))
    design[0::2] = np.c_[a[:, 0], -a[:, 1], np.ones(len(a)), np.zeros(len(a))]
    design[1::2] = np.c_[a[:, 1], a[:, 0], np.zeros(len(a)), np.ones(len(a))]
    (p, q, tx, ty), *_ = np.linalg.lstsq(design, b.ravel(), rcond=None)
    model = fit_similarity(points, noisy, ORIGIN)
    assert model.zoom == pytest.approx(np.hypot(p, q))
    assert model.rotation == pytest.approx(np.arctan2(q, p))
    assert model.shift == pytest.approx((tx, ty))


def test_robust_fit_ignores_wrong_tracks(points):
    rng = np.random.default_rng(6)
    target = TRUTH.apply(points, ORIGIN) + rng.normal(0, 0.1, points.shape)
    wrong = rng.choice(len(points), 18, replace=False)             # 30 % outliers
    target[wrong] += rng.uniform(15, 40, (18, 2))
    plain = fit_similarity(points, target, ORIGIN)
    fit = fit_similarity_robust(points, target, ORIGIN)
    assert abs(plain.zoom - TRUTH.zoom) > 5 * abs(fit.model.zoom - TRUTH.zoom)
    assert fit.model.zoom == pytest.approx(TRUTH.zoom, abs=2e-3)
    assert fit.model.shift == pytest.approx(TRUTH.shift, abs=0.2)
    assert not fit.inliers[wrong].any()
    assert fit.inliers.sum() == len(points) - 18


def test_degenerate_inputs_are_rejected():
    with pytest.raises(ValueError):
        fit_similarity(np.ones((4, 2)), np.ones((4, 2)), ORIGIN)
    with pytest.raises(ValueError):
        fit_similarity_robust(np.zeros((2, 2)), np.zeros((2, 2)), ORIGIN)
