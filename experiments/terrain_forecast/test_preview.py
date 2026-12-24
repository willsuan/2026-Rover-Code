import numpy as np
import pytest

from .preview import preview, rasterize, ROWS, COLS, X_MIN, Y_MIN, RES, SHAPE
from .sensor import SHAPE as DISPARITY
from .tracks import geometry, positions, sample, tracks


def test_even_odd_cell_medians_and_empty_cells():
    x = X_MIN + RES * np.array([1.5] * 2 + [2.5] * 5 + [3.5] + [-1])
    y = np.full_like(x, Y_MIN + RES * 0.5)
    h = np.array([0.02, 0.04, 0.03, 0.04, 0.05, 0.06, 0.20, 0.14, 0.02])
    field = rasterize(x, y, h)
    np.testing.assert_allclose(field[0, 0, :4], [0, 0.03, 0.05, 0])
    np.testing.assert_allclose(field[1, 0, :4], [0, 2 / 6, 5 / 6, 0])
    assert np.count_nonzero(field[1]) == 2


def test_no_visible_ground_returns_explicit_unknown():
    v = preview(np.zeros(DISPARITY, np.uint16))
    assert v.reason and v.plane is None and not v.field.any()


def test_projection_midpoint_and_causality():
    p = np.zeros((2, 5, 3))
    p[0, :, 0] = np.arange(1, 6) * 0.1
    p[1, :, 2] = np.pi
    x, y = positions(p)
    assert x.shape == (2, 5, 6, 5, 3)
    center = geometry()[:, 2, 1]
    np.testing.assert_allclose(x[0, 0, :, 2, 1], center[:, 0] + 0.05)
    np.testing.assert_allclose(y[0, 0, :, 2, 1], center[:, 1])
    np.testing.assert_allclose(x[1, 0, :, 2, 1], -center[:, 1])
    np.testing.assert_allclose(y[1, 0, :, 2, 1], center[:, 0])
    p[:, 2:] += 0.4
    np.testing.assert_allclose(positions(p)[0][:, :2], x[:, :2])


def test_interpolation_respects_observation_weight_and_boundaries():
    f = np.zeros((1, *SHAPE), np.float32)
    f[0, 0, 0, 0] = 0.12
    f[0, 1, 0, 0] = 1.0
    f[0, 0, 0, 1] = 0.06
    f[0, 1, 0, 1] = 0.5
    x = X_MIN + np.array([0.5, 1.0, 1.5, COLS + 0.6]) * RES
    y = np.full(4, Y_MIN + 0.5 * RES)
    v = sample(f, x[None], y[None])
    np.testing.assert_allclose(
        v[0], [[0.12, 1], [0.1, 0.75], [0.06, 0.5], [0, 0]], atol=1e-6
    )
    f[0, 1] = 0
    assert not tracks(f, np.zeros((4, 20, 3))).any()
    f[0, 1, 0, 0] = 1.2
    with pytest.raises(ValueError):
        sample(f, x, y)


def test_known_points_in_rendered_branch():
    pytest.importorskip("mujoco")
    from .fork import generate, start

    v = generate(57, "fit", 2)
    flat, left, right = [preview(start(v, i)[1].observation) for i in range(3)]
    for a in (flat, left, right):
        assert not a.reason and a.points > 500
    mid = ROWS // 2

    def positive(view):
        return (view.field[0] > 0.035) & (view.field[1] > 0.35)

    assert positive(left)[mid:].sum() > 15
    assert positive(right)[:mid].sum() > 15
    assert positive(flat).sum() < 5
