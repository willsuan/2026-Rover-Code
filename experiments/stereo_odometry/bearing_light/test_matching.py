"""Known signed disparities, image warps and exposure changes."""

import cv2
import numpy as np
import pytest

from ..attitude import exp
from ..distant import angles, support
from ..distant.test_support import pair, texture
from . import matching

native = pytest.importorskip("_stereo_bearing")


@pytest.mark.parametrize("d", [-3, -1, 0, 1, 5, 19, 76, 120])
def test_signed_peak_and_reciprocity(d):
    left = texture()
    right = np.roll(left, -d, axis=1)
    points = np.array([[165.0, 120.0], [181.2, 181.4], [352.6, 216.0]])
    actual = native.stereo(left, right, points)
    check = native.stereo(right, left, points - [d, 0], True)
    np.testing.assert_allclose(actual, d, atol=0.08)
    np.testing.assert_allclose(check, d, atol=0.08)
    assert matching.reverse_ok(pair(left, d), points, actual).all()


def test_flat_ambiguous_and_outside_are_not_tracks():
    left = texture()
    blank = np.full_like(left, 125)
    points = np.array([[180.0, 150.0]])
    assert np.isnan(native.stereo(left, blank, points)).all()
    repeated = np.tile(left[:, :16], (1, 32))
    assert np.isnan(native.stereo(repeated, repeated, points)).all()
    outside = np.array([[0.0, 0.0], [510.0, 382.0], [np.nan, 44.0], [np.inf, 53.0]])
    matrices = np.repeat(np.eye(2)[None], len(outside), axis=0)
    assert np.isnan(native.stereo(left, left, outside)).all()
    assert np.isnan(native.track(left, left, outside, outside, matrices)).all()
    assert np.isnan(native.track(blank, left, points, points, np.eye(2)[None])).all()
    with pytest.raises(ValueError):
        native.stereo(left[:-1], left, points)
    with pytest.raises(ValueError):
        native.track(left, left, points, points, np.eye(3)[None])
    with pytest.raises(TypeError):
        native.stereo(left.astype(float), left, points)
    with pytest.raises(TypeError):
        native.stereo(left, left, points.astype("f4"))


def grid():
    return np.array(
        [(x, y) for x in range(70, 450, 27) for y in range(45, 330, 31)], float
    )


def test_direct_registration_with_gradient_and_rotation():
    left = cv2.GaussianBlur(texture(), (5, 5), 0.8)
    a = cv2.getRotationMatrix2D((256.0, 192.0), 6.0, 1.05)
    a[:, 2] += [0.36, -0.24]
    moved = cv2.warpAffine(left, a, (512, 384), flags=cv2.INTER_CUBIC)
    y, x = np.ogrid[:384, :512]
    changed = np.clip(np.rint(0.58 * moved + 25 + 0.16 * x + 0.10 * y), 0, 255).astype(
        "u1"
    )
    p = grid()
    target = p @ a[:, :2].T + a[:, 2]
    start = target + np.array([0.7, -0.4])
    jac = np.repeat(a[None, :, :2], len(p), axis=0)
    tracked = native.track(left, changed, p, start, jac, True)
    valid = np.isfinite(tracked[:, 0])
    assert valid.mean() > 0.90
    errors = np.linalg.norm(tracked[valid, :2] - target[valid], axis=1)
    assert np.median(errors) < 0.08 and np.percentile(errors, 95) < 0.20
    assert (tracked[valid, 2:4] >= 0.70).all() and (tracked[valid, 4] < 0.4).all()


def test_projection_and_pure_rotation_recovery():
    reference = cv2.GaussianBlur(texture(), (5, 5), 0.9)
    step = np.eye(4)
    true = exp([0.002, 0.01, -0.015])
    step[:3, :3] = true @ exp([0.0003, -0.00075, 0.0002])
    step[:3, 3] = [0.02, 0.06, 1.60]
    f = support.FOCAL
    x, y = support.CENTER
    intrinsics = np.array([[f, 0, x], [0, f, y], [0, 0, 1]])
    h = intrinsics @ true.T @ np.linalg.inv(intrinsics)
    target = cv2.warpPerspective(reference, h, (512, 384), flags=cv2.INTER_CUBIC)
    current = np.rint(0.6 * target + 68).astype("u1")
    first = pair(reference, 0)
    final = pair(current, 0)
    cue = matching.forecast(first, step)
    assert len(cue.anchor) > 100
    for mode in ("gain", "warp", "plane"):
        tracks, counts = matching.measure(first, final, cue, mode)
        assert counts["retained"] > 100
        update = angles.solve(tracks, step, "joint")
        assert update.omega is not None
        np.testing.assert_allclose(
            update.omega, [-0.0003, 0.00075, -0.0002], atol=0.00012
        )


def test_empty_predictions():
    left = pair(np.zeros((384, 512), "u1"), 0)
    step = np.eye(4)
    step[:3, 3] = [0.0, 0.0, 1.5]
    cue = matching.forecast(left, step)
    for mode in ("native", "gain", "warp", "plane"):
        assert len(matching.measure(left, left, cue, mode)[0]) == 0
