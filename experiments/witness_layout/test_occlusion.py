"""Independent checks of the post-hoc all-direction visibility bound."""

from math import cos, sin
import numpy as np
import pytest
from table_witness import fixture as F, measure as M
from . import occlusion as C


def square(x=0, y=0):
    return np.array(
        [[-0.02, 0.02, 0], [0.02, 0.02, 0], [0.02, -0.02, 0], [-0.02, -0.02, 0]]
    ) + [x, y, 0]


def test_protection_radius_requires_gap_and_positive_ray_segment():
    eye = np.array([0, 0, 0.6])
    axes = np.eye(3)
    polygons = np.array([square(), square(0.1, 0.1)])
    half = np.array([0.05, 0.05, 0.01])

    def check(radius, z):
        return C.certificates(polygons, eye, [0, 0, z], axes, half, radius, 0).tolist()

    assert check(0.05, 0.02) == [True, False]
    assert check(2, 0.02) == [False, False]
    assert check(0.05, -0.02) == [False, False]
    assert check(0.05, 0.65) == [False, False]
    with pytest.raises(ValueError):
        check(-0.1, 0.02)


def test_ink_cells_conserve_print_area():
    for code in M.WITNESS:
        cells = C.black_cells(code, square())
        coverage = np.mean(F.marker(code) == 0)
        assert len(cells) / 36 == pytest.approx(coverage)
        assert np.max(np.abs(cells)) <= 0.020001
        lengths = np.linalg.norm(cells - np.roll(cells, 1, axis=1), axis=2)
        np.testing.assert_allclose(lengths, 0.04 / 6)


def test_certified_tilted_cells_pass_independent_explicit_ray_box_check():
    a = 0.19
    axes = np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])
    center = np.array([0.012, -0.01, 0.035])
    half = np.array([0.022, 0.021, 0.018])
    eye = np.array([0.1, 0.06, 0.67])
    radius = 0.05
    cells = C.black_cells(49, square())
    mask = C.certificates(cells, eye, center, axes, half, radius, 0)
    assert 0 < mask.sum() < len(cells)
    corners = cells[mask].reshape(-1, 3)
    for theta in np.linspace(0, 2 * np.pi, 67):
        current = eye + radius * np.array([cos(theta), sin(theta), 0.0])
        local = (current - center) @ axes
        rays = (corners - current) @ axes
        entry = (-half - local) / rays
        leave = (half - local) / rays
        tmin = np.maximum(np.minimum(entry, leave).max(1), 0.0)
        tmax = np.minimum(np.maximum(entry, leave).min(1), 1.0)
        assert (tmin < tmax).all()
