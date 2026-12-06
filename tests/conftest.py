"""Synthetic imagery with known ground truth, shared by the test modules."""

import numpy as np
import pytest

from lunar_odometry.sampling import bilinear
from lunar_odometry.sift import gaussian_blur


def make_texture(shape=(160, 200), seed=0):
    """A smooth random texture with detail at several scales, in [0, 1]."""
    rng = np.random.default_rng(seed)
    image = sum(weight * gaussian_blur(rng.random(shape), sigma)
                for sigma, weight in ((1.0, 1.0), (2.5, 2.0), (6.0, 4.0)))
    return (image - image.min()) / (image.max() - image.min())


def warp_similarity(image, zoom=1.0, rotation=0.0, shift=(0.0, 0.0)):
    """Move the image content by ``x' - c = zoom * R(rotation) (x - c) + shift``."""
    h, w = image.shape
    centre = np.array([(w - 1) / 2, (h - 1) / 2])
    yy, xx = np.indices(image.shape, dtype=float)
    dx, dy = xx - centre[0] - shift[0], yy - centre[1] - shift[1]
    cos, sin = np.cos(rotation), np.sin(rotation)
    source_x = centre[0] + (cos * dx + sin * dy) / zoom
    source_y = centre[1] + (-sin * dx + cos * dy) / zoom
    values, _ = bilinear(image, source_x, source_y)
    return values


@pytest.fixture(scope="session")
def texture():
    return make_texture()
