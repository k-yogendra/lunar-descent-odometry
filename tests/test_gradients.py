import numpy as np

from lunar_odometry.gradients import spatial_gradients, temporal_difference
from lunar_odometry.sampling import shift_image
from lunar_odometry.sift import gaussian_blur


def test_gradients_of_a_plane_are_its_slopes():
    yy, xx = np.indices((8, 9), dtype=float)
    ix, iy = spatial_gradients(0.5 * xx - 2.0 * yy)
    np.testing.assert_allclose(ix[1:-1, 1:-1], 0.5)
    np.testing.assert_allclose(iy[1:-1, 1:-1], -2.0)


def test_border_is_zero():
    ix, iy = spatial_gradients(np.random.default_rng(0).random((6, 7)))
    for gradient in (ix, iy):
        assert not gradient[0].any() and not gradient[-1].any()
        assert not gradient[:, 0].any() and not gradient[:, -1].any()


def test_temporal_difference_does_not_wrap_unsigned_images():
    dark, bright = np.full((2, 2), 10, np.uint8), np.full((2, 2), 250, np.uint8)
    np.testing.assert_array_equal(temporal_difference(bright, dark), -240.0)


def test_brightness_constancy_holds_for_a_small_shift(texture):
    smooth = gaussian_blur(texture, 3.0)                 # the linearisation needs a smooth image
    u, v = 0.3, -0.2
    ix, iy = spatial_gradients(smooth)
    it = temporal_difference(smooth, shift_image(smooth, u, v))
    inner = (slice(5, -5), slice(5, -5))
    residual = ix * u + iy * v + it
    assert np.abs(residual[inner]).mean() < 0.25 * np.abs(it[inner]).mean()
