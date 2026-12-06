import numpy as np

from lunar_odometry.sampling import bilinear, patch_grid, shift_image


def test_integer_positions_return_the_pixels():
    image = np.arange(12.0).reshape(3, 4)
    yy, xx = np.indices(image.shape)
    values, inside = bilinear(image, xx, yy)
    assert inside.all()
    np.testing.assert_allclose(values, image)


def test_interpolation_is_exact_on_a_plane():
    yy, xx = np.indices((6, 7), dtype=float)
    plane = 2.0 * xx - 3.0 * yy + 1.0
    x, y = np.array([0.25, 3.5, 5.9]), np.array([4.75, 0.1, 2.0])
    values, inside = bilinear(plane, x, y)
    assert inside.all()
    np.testing.assert_allclose(values, 2.0 * x - 3.0 * y + 1.0)


def test_positions_outside_the_image_are_flagged_and_zeroed():
    image = np.ones((4, 5))
    values, inside = bilinear(image, np.array([-0.1, 4.0, 4.01, 2.0]), np.array([1.0, 3.0, 1.0, 3.5]))
    assert inside.tolist() == [False, True, False, False]
    assert values.tolist() == [0.0, 1.0, 0.0, 0.0]


def test_shift_image_moves_content_by_whole_pixels(texture):
    moved = shift_image(texture, 3, -2)
    np.testing.assert_allclose(moved[10:50, 10:60], texture[12:52, 7:57])


def test_patch_grid_is_centred():
    dx, dy = patch_grid(2)
    assert dx.shape == dy.shape == (5, 5)
    assert dx[0, 0] == dy[0, 0] == -2 and dx[2, 2] == dy[2, 2] == 0
    assert dx[0, 4] == 2 and dy[4, 0] == 2
