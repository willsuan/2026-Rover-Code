"""Independent camera geometry checks, including no-return and masked pixels."""

import numpy as np
import pytest
from terrain_forecast import preview as G, sensor as S
from hazard_map import features

from . import cache, project as P


def planar(abc, h):
    a, b, c = abc
    d = np.sqrt(1 + a * a + b * b)
    n = np.array([-a, -b, 1.0]) / d
    z = (h + c / d - n @ S.OFFSET) / (G.directions() @ n)
    return np.where((z > 0.3) & (z < 9), np.rint(S.SCALE / z), 0).astype("u2")


@pytest.mark.parametrize(
    "plane", [(0, 0, -0.42), (0.06, -0.05, -0.43), (-0.03, 0.07, -0.36)]
)
def test_quantized_opaque_plane(plane):
    u, v, _ = P.pixels(plane)
    inside = (u > 2) & (v > 2) & (u < S.SHAPE[1] - 3) & (v < S.SHAPE[0] - 3)
    assert np.all(inside.sum((1, 2)) > 1750)
    assert np.max(P.residuals(planar(plane, 0), plane)[inside]) < -0.45
    assert np.min(P.residuals(planar(plane, 0.17), plane)[inside]) > 0.8
    for k, height in enumerate(P.LAYERS):
        errors = P.residuals(planar(plane, height), plane)
        assert np.max(abs(errors[k][inside[k]])) < 0.055


def test_invalid_identity_and_support():
    empty = np.zeros(S.SHAPE, "u2")
    assert not P.patch(empty).channels.any()
    for invalid in (
        empty.astype("f4"),
        empty[None],
        empty[:, 1:],
        np.stack([empty] * 5),
    ):
        with pytest.raises(ValueError):
            P.patch(invalid)
    assert not P.residuals(empty, (0, 0, -0.42)).any()
    plane = (0.05, 0.07, -0.37)
    d = planar(plane, 0.17)
    active = P.residuals(d, plane)
    # Summing projections from disjoint masks must recover the original.
    i = np.indices(S.SHAPE)[0] % 2
    even = P.residuals(np.where(i, d, 0), plane)
    odd = P.residuals(np.where(i, 0, d), plane)
    np.testing.assert_allclose(even + odd, active, atol=1e-6)
    assert ((even > 0.1) & (even < 0.9)).sum() > 2000


def test_single_camera_and_control():
    u = planar((0.01, 0.04, -0.42), 0)
    d = dict(
        frames=np.tile(u, (1, 5, 1, 1)), height=np.zeros((1, *features.PLAN), "f4")
    )
    x = cache.extract(d)
    cache.check(x, 1)
    d["frames"][:, 1:] = 0
    for k, v in cache.extract(d).items():
        np.testing.assert_array_equal(x[k], v)
    a = x["features"]
    z = P.ablate(a, "measured")
    assert not z[:, P.RAY].any() and a[:, P.RAY].any()
    for k in ("rays", "local"):
        np.testing.assert_array_equal(P.ablate(a, k), a)
    z[:, P.RAY] = a[:, P.RAY]
    np.testing.assert_array_equal(z, a)
    with pytest.raises(ValueError):
        P.ablate(a, "burst")
    x["single"][:, 1] = 0
    with pytest.raises(ValueError):
        cache.check(x, 1)
