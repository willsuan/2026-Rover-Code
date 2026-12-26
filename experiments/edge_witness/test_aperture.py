import numpy as np
from static_witness import field
from table_witness.fixture import surveyed
from . import aperture as A


def test_exact_maximum_and_closed_interval():
    points = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 0.0],
            [85, -500],
            [940, 1],
            [300, -4],
        ]
    )
    angle = field.MAX_YAW
    result, phase = A.maximum(points, angle)
    assert np.all(np.abs(phase) <= angle)
    theta = np.linspace(-angle, angle, 1001)[:, None]
    cosine, sine = np.cos(theta), np.sin(theta)
    x = cosine * points[:, 0] - sine * points[:, 1]
    y = cosine * points[:, 1] + sine * points[:, 0]
    values = np.stack((-x, x, -y, y), axis=2).max(axis=0)
    assert np.all(result >= values - 1e-12)
    assert np.max(result - values) < 1e-6


def test_native_clearance_and_first_outside_corner():
    for c in surveyed():
        native = A.corners(c, 160, centers=False)
        assert np.allclose(native, field.corners(c), atol=1e-10, rtol=0)
        for yaw in (0.0, field.MAX_YAW):
            start = A.first(c, yaw, False)
            center = A.first(c, yaw, True)
            assert 160 < start["width"] <= center["width"] <= 256
            assert start["minimum_mm"] <= 0
            assert A.clearance(c, start["width"] - 2, yaw)["minimum_mm"] > 0
            widths = [A.clearance(c, w, yaw)["minimum_mm"] for w in A.WIDTHS]
            assert all(x > y for x, y in zip(widths, widths[1:]))
