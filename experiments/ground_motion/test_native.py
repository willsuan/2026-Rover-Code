"""Cross-check every sample and derivative before comparing complete frames."""

from dataclasses import replace
import numpy as np
import pytest
from visual_motion import scene as S
from . import native, plane as P

fast = pytest.importorskip("_ground_alignment")


def frame(seed=1):
    rng = np.random.default_rng(seed)
    f = P.image(rng.integers(0, 256, (120, 192), dtype=np.uint8), S.MOUNT.calibration)
    xyz = rng.uniform([-0.75, -0.5, 1.0], [0.75, 0.3, 1.6], size=(630, 3))
    grey = rng.integers(0, 256, len(xyz)).astype(float)
    return P.Frame(xyz, grey, f.differential)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("reverse", [True, False])
def test_derivative_table(sign, reverse):
    a = frame()
    r = P.Geometry(S.MOUNT)
    q = native.Native(S.MOUNT)
    m = S.MOUNT.body_from_optical[:3, :3].copy() * sign
    d = np.array([0.02, -0.01, 0.004])
    e, j = r.residuals(a, m, d, 0.913, reverse)
    en, jn = q.residuals(a, m, d, 0.913, reverse)
    assert np.array_equal(e, en)
    assert np.allclose(j, jn, atol=1e-11, rtol=1e-13)


@pytest.mark.parametrize("seed", range(5))
def test_all_proposals(seed):
    g = P.Geometry(S.MOUNT)
    n = native.Native(S.MOUNT)
    a = frame(seed)
    m = S.MOUNT.body_from_optical[:3, :3].copy()
    for q in (None, np.array([0.045, 0.003, 0.0])):
        x = g.search(a, m, 1.13, q)
        y = n.search(a, m, 1.13, q)
        assert np.array_equal(x[0], y[0])
        assert np.allclose(x[1:], y[1:], rtol=1e-12, atol=1e-12)


def test_layout_and_bounds():
    a = frame()
    p, q, v = a.points, a.intensity, a.gradient
    values = [p, q, v, np.eye(3), P.grid(), 1.0]
    for i, changed in [
        (0, p.astype("f4")),
        (1, q[:-1]),
        (1, q[::-1]),
        (2, v[:, ::-1]),
        (2, v[:, :80]),
        (3, np.full((3, 3), np.nan)),
        (4, np.zeros((119, 3))),
        (5, 0.0),
    ]:
        x = values.copy()
        x[i] = changed
        with pytest.raises(ValueError):
            fast.search(*x)
    with pytest.raises(ValueError):
        native.Native(
            replace(S.MOUNT, calibration=replace(S.MOUNT.calibration, f_px=110.0))
        )
    with pytest.raises(ValueError):
        fast.terms(p, q, v, np.eye(3), np.array([1.0, -1.0, 0.0]), 1.0, False)
    with pytest.raises(ValueError):
        fast.search(p, q, np.full_like(v, np.nan), np.eye(3), P.grid(), 1.0)
