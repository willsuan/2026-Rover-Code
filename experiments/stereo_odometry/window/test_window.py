"""Numerical checks on independent geometry and causal readouts."""

from dataclasses import replace
import cv2
import numpy as np
import pytest
from .. import motion as M, sparse
from ..perturb import CAM
from . import bundle as B, capture as C, landmarks as L, tracker as T


def sequence(n=7, count=56, noise=0.0, missing=False):
    rng = np.random.default_rng(103)
    xyz = M.bearings(CAM, rng.uniform([96, 80], [400, 310], (count, 2))) * rng.uniform(
        2.5, 9.0, (count, 1)
    )
    increment = M.transform(
        cv2.Rodrigues(np.array([0.004, -0.012, 0.001]))[0], [-0.02, 0.003, -0.095]
    )
    obs = []
    for i in range(n + 1):
        z = M.apply(np.linalg.matrix_power(increment, i), xyz)
        px = M.project(CAM, z) + rng.normal(0, noise, (count, 2))
        d = CAM.f_px * CAM.baseline_m / z[:, 2] + rng.normal(0, noise, count)
        if missing:
            d[i % 3 :: 9] = np.nan
        obs.append((px, d))
    pairs = []
    for i in range(1, n + 1):
        x, d = obs[i - 1]
        y, e = obs[i]
        v = np.isfinite(d)
        data = sparse.Tracks(x[v], y[v], d[v], e[v], np.zeros(int(v.sum())))
        estim = M.solve(CAM, data, "stereo")
        pairs.append(
            C.Pair(
                i,
                100000,
                data,
                dict(accepted=True, transform=estim.previous_from_current.tolist()),
            )
        )
    return pairs, increment


def test_long_constraints_join_once_and_keep_orientation():
    pairs, advance = sequence()
    landmarks = L.build(CAM, pairs[:4])
    assert np.array_equal(landmarks.counts(), np.full(56, 5))
    out = B.solve(CAM, pairs[:4])
    for i, pose in enumerate(out.camera_from_first):
        np.testing.assert_allclose(
            pose, np.linalg.matrix_power(advance, i), atol=1.0e-8, rtol=0.0
        )
    assert out.long == 56
    gate = T.Tracker(CAM, 3)
    first = gate.update(pairs[0])
    saved = first.rolling.copy()
    for pair in pairs[1:]:
        result = gate.update(pair)
        for x in (result.relative, result.rolling):
            np.testing.assert_allclose(x, M.invert(advance), rtol=0.0, atol=1.0e-8)
    np.testing.assert_array_equal(saved, first.rolling)
    assert len(gate._history) == 3


def test_derivatives_all_pose_and_landmark_axes():
    pairs, _ = sequence(n=2, noise=0.05)
    z = L.build(CAM, pairs)
    expected, j, g = B.linearize(CAM, z.poses, z.points, z)
    eps = 1.0e-6
    for k in range(9):

        def varied(h):
            delta = np.zeros((2, 6))
            points = z.points.copy()
            if k < 6:
                delta[:, k] = h
            else:
                points[:, k - 6] += h
            return B.linearize(CAM, B.update(z.poses, delta), points, z)[0]

        numeric = (varied(eps) - varied(-eps)) / (2 * eps)
        analytic = j[:, :, k] * (z.camera != 0)[:, None] if k < 6 else g[:, :, k - 6]
        np.testing.assert_allclose(numeric, analytic, rtol=2.0e-6, atol=1.0e-6)
    assert np.isfinite(expected).all()


def test_reduced_normal_equation_equals_joint_dense_solution():
    pairs, _ = sequence(n=3, noise=0.08, count=28, missing=True)
    z = L.build(CAM, pairs)
    y, j, g = B.linearize(CAM, z.poses, z.points, z)
    e, w = B.residual(z, y, 0.6, 0.25)
    step, land = B.reduce(z, j, g, e, w)
    p = 6 * len(pairs)
    mat = np.zeros((len(y), 3, p + 3 * len(z.points)))
    for i, (cam, idx) in enumerate(zip(z.camera, z.point, strict=True)):
        if cam:
            mat[i, :, (cam - 1) * 6 : cam * 6] = j[i]
        mat[i, :, p + idx * 3 : p + (idx + 1) * 3] = g[i]
    m = mat.reshape(-1, mat.shape[-1])
    h = m.T @ (w.ravel()[:, None] * m)
    ridge = np.full(len(h), 1.0e-9)
    ridge[:p] = 1.0e-8
    joint = np.linalg.solve(h + np.diag(ridge), m.T @ (w * e).ravel())
    np.testing.assert_allclose(
        joint, np.r_[step.ravel(), land.ravel()], rtol=1.0e-6, atol=1.0e-9
    )


def test_broken_chain_and_interruptions():
    pairs, _ = sequence(n=4)
    interrupted = replace(
        pairs[1], duration=C.GAP + 1, status=dict(accepted=False, reason="capture_gap")
    )
    f = T.Tracker(CAM)
    f.update(pairs[0])
    lost = f.update(interrupted)
    assert (
        lost.reason == "capture_gap" and lost.rolling is None and lost.relative is None
    )
    assert f.update(pairs[2]).poses == 2
    with pytest.raises(ValueError, match="broken"):
        f.update(pairs[2])
    with pytest.raises(ValueError, match="aborted"):
        f.update(pairs[3])
    with pytest.raises(M.Lost, match="broken"):
        L.build(CAM, pairs[::2])


def test_changed_disparity_at_shared_point_is_not_a_new_observation():
    pairs, _ = sequence(n=2)
    pairs[1].tracks.disparity[0] += 0.015
    with pytest.raises(ValueError, match="disparity changed"):
        L.build(CAM, pairs)
    with pytest.raises(ValueError, match="duplicate"):
        L.keys(np.ones((4, 2)))


def test_unstable_refinement_retains_valid_pair_then_resets():
    pairs, _ = sequence(n=3)

    def fail(cam, history, **kwargs):
        if len(history) > 1:
            raise M.Lost("bad_solution")
        return B.solve(cam, history, **kwargs)

    f = T.Tracker(CAM, solver=fail)
    assert f.update(pairs[0]).poses == 2
    result = f.update(pairs[1])
    assert result.reason == "bad_solution"
    np.testing.assert_array_equal(result.rolling, pairs[1].pose)
    assert f.update(pairs[2]).poses == 2
