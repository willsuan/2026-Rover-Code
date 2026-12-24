"""Validate the sparse reduction separately from camera tracking."""

from dataclasses import replace
import numpy as np
import pytest
from . import landmarks as L, bundle as B, native as N
from .test_window import CAM, sequence
from .. import motion as M

backend = pytest.importorskip("_stereo_window")


@pytest.mark.parametrize("n", [1, 2, 4, 6])
@pytest.mark.parametrize("ratio", [0.1, 1.0, 4.0])
def test_native_and_dense_elimination(n, ratio):
    pairs, _ = sequence(n=n, noise=0.1, missing=True, count=24)
    z = L.build(CAM, pairs)
    model = N.prepare(CAM, z)
    a, b, state = N.step(model, z.poses, z.points, 0.55, ratio)
    expected, j, g = B.linearize(CAM, z.poses, z.points, z)
    e, w = B.residual(z, expected, 0.55, ratio)
    compare, local = B.reduce(z, j, g, e, w)
    np.testing.assert_allclose(
        np.r_[a.ravel(), b.ravel()],
        np.r_[compare.ravel(), local.ravel()],
        atol=1.0e-9,
        rtol=1.0e-7,
    )
    np.testing.assert_allclose(
        np.sort(state.squared_errors()), np.sort((e[:, :2] ** 2).sum(1)), atol=1.0e-10
    )
    # Independent dense joint solve checks the reduced RHS sign and both regularizers.
    d = 6 * n
    A = np.zeros((len(j), 3, d + 3 * len(z.points)))
    for i, (c, p) in enumerate(zip(z.camera, z.point, strict=True)):
        if c:
            A[i, :, 6 * c - 6 : 6 * c] = j[i]
        A[i, :, d + 3 * p : d + 3 * p + 3] = g[i]
    A = A.reshape(-1, A.shape[-1])
    reg = np.full(A.shape[1], 1.0e-9)
    reg[:d] = 1.0e-8
    x = np.linalg.solve(
        A.T @ (w.ravel()[:, None] * A) + np.diag(reg), A.T @ (w * e).ravel()
    )
    np.testing.assert_allclose(np.r_[a.ravel(), b.ravel()], x, rtol=1.0e-6, atol=1.0e-9)


def test_all_iterations_and_point_updates():
    pairs, _ = sequence(n=4, count=170, missing=True, noise=0.12)
    for iterations in (1, 5, 6, 8):
        expected = B.solve(CAM, pairs, ratio=0.1, iterations=iterations)
        result = N.solve(CAM, pairs, ratio=0.1, iterations=iterations)
        for field in ("iterations", "long", "support"):
            assert getattr(result, field) == getattr(expected, field)
        np.testing.assert_allclose(
            result.camera_from_first, expected.camera_from_first, atol=1.0e-9
        )
        np.testing.assert_allclose(result.scene, expected.scene, atol=1.0e-7)
        assert result.median_before == pytest.approx(
            expected.median_before, abs=1.0e-10
        )
        assert result.median_after == pytest.approx(expected.median_after, abs=1.0e-10)


def test_invalid_arrays_and_state_ownership():
    pairs, _ = sequence(n=2)
    obs = L.build(CAM, pairs)
    m = N.prepare(CAM, obs)
    with pytest.raises(ValueError):
        m.reduce(obs.poses, obs.points[::2], 0.75, 1.0)
    with pytest.raises(ValueError):
        m.reduce(obs.poses.astype("f4"), obs.points, 0.75, 1.0)
    with pytest.raises(ValueError):
        m.reduce(obs.poses, obs.points[::-1], 0.75, 1.0)
    with pytest.raises(ValueError):
        m.reduce(obs.poses, obs.points, 1.0, np.nan)
    with pytest.raises(M.Lost, match="invalid_landmark"):
        N.step(m, obs.poses, -obs.points, 0.55, 1.0)
    buf = bytearray(obs.points.nbytes + 1)
    bad = np.ndarray(obs.points.shape, dtype="f8", buffer=buf, offset=1)
    with pytest.raises(ValueError, match="alignment"):
        m.reduce(obs.poses, bad, 0.75, 1.0)
    bad = obs.point.copy()
    bad[1] = bad[0]
    with pytest.raises(ValueError, match="duplicate"):
        N.prepare(CAM, replace(obs, point=bad))
    for value in (-1, 2**62):
        bad[1] = value
        with pytest.raises(ValueError, match="index"):
            N.prepare(CAM, replace(obs, point=bad))
    state = m.reduce(obs.poses, obs.points, 0.55, 1.0)
    prior = state.equations()[0]
    obs.measurements[:] = np.inf
    np.testing.assert_array_equal(
        m.reduce(obs.poses, obs.points, 0.55, 1.0).equations()[0], prior
    )
    prior[:] = np.nan
    assert np.isfinite(state.equations()[0]).all()
    with pytest.raises(ValueError):
        state.recover(np.zeros(11))


def test_audit_rejects_fallback_or_accumulated_drift():
    from . import native_audit as audit, tracker

    stats = audit.Difference()
    x = tracker.Step(np.eye(4), np.eye(4), "", 4, 90, 45, 6, 0.1, 0.08)
    with pytest.raises(ValueError, match="decision"):
        stats.update(x, replace(x, reason="singular_camera"))
    with pytest.raises(ValueError, match="coverage"):
        stats.update(x, replace(x, rolling=None))
    y = x.rolling.copy()
    y[0, 3] = 8.0e-7
    for i in range(12):
        stats.update(x, replace(x, rolling=y))
    with pytest.raises(ValueError, match="path"):
        stats.update(x, replace(x, rolling=y))


def test_native_report_driver_and_rejection():
    from . import native_audit as audit, tracker

    pairs, _ = sequence(n=5, count=35, noise=0.1)
    reader = tracker.Tracker(CAM, 4, 0.1, 6)
    rows = []
    for pair in pairs:
        s = reader.update(pair)
        rows.append(dict(index=pair.index, **vars(s)))
    result, times = audit.audit(CAM, pairs, rows)
    assert result["accepted"] == len(times) == 5 and result["worst"]["origin"] < 1.0e-8
    rows[-1]["iterations"] += 1
    with pytest.raises(ValueError, match="reference"):
        audit.audit(CAM, pairs, rows)
