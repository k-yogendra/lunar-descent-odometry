import numpy as np

from lunar_odometry.features import (min_eigenvalue, select_features, structure_tensor,
                                     trackability, window_sums)
from lunar_odometry.gradients import spatial_gradients


def test_window_sums_match_brute_force():
    a = np.random.default_rng(1).random((9, 11))
    sums = window_sums(a, 2)
    assert sums.shape == (5, 7)
    for i, j in ((0, 0), (2, 3), (4, 6)):
        np.testing.assert_allclose(sums[i, j], a[i:i + 5, j:j + 5].sum())


def test_min_eigenvalue_separates_flat_edge_and_corner():
    flat, edge, corner = np.zeros((2, 2)), np.diag([9.0, 0.0]), np.diag([9.0, 4.0])
    assert min_eigenvalue(flat) == 0
    assert min_eigenvalue(edge) == 0
    assert min_eigenvalue(corner) == 4


def test_trackability_equals_per_window_eigenvalues(texture):
    radius = 3
    scores = trackability(texture, radius)
    ix, iy = spatial_gradients(texture)
    for x, y in ((10, 12), (57, 40), (150, 99)):
        expected = min_eigenvalue(structure_tensor(ix, iy, x, y, radius))
        np.testing.assert_allclose(scores[y - radius, x - radius], expected, atol=1e-10)


def test_selected_features_are_spaced_and_strongest_first(texture):
    points = select_features(texture, max_points=40, window_radius=3, min_distance=12)
    assert points.shape == (40, 2)
    gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
    assert gaps[~np.eye(len(points), dtype=bool)].min() >= 12
    scores = trackability(texture, 3)
    values = scores[points[:, 1].astype(int) - 3, points[:, 0].astype(int) - 3]
    assert (np.diff(values) <= 1e-12).all()
    assert values[0] == scores.max()


def test_edges_and_flat_regions_yield_no_features():
    assert len(select_features(np.full((40, 40), 0.5))) == 0
    step = np.zeros((40, 40))
    step[:, 20:] = 1.0                                   # a straight edge: aperture problem
    assert len(select_features(step)) == 0
