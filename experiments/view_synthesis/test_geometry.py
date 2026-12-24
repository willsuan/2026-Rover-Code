from __future__ import annotations
from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from stereo_odometry import motion
from stereo_quality.data import Images, Stereo

from . import conditions, dataset, projection, samples


def recording(seed=23, *, disparity=19, offset=4.25):
    cam = Stereo(176, 96, 140, 88.15, 47.5, offset, 0.2, 64)
    rng = np.random.default_rng(seed)
    texture = rng.integers(0, 256, (96, 176 + disparity), dtype=np.uint8)
    texture = cv.GaussianBlur(texture, (3, 3), 0.7)
    return Images(cam, texture[:, :176], texture[:, disparity:])


def test_plane_and_zero_motion():
    a = recording()
    s = samples.surface(a, every=3)
    assert len(s) > 900
    assert np.abs(s.d - 19).mean() < 0.06
    q = projection.project(s, np.eye(4))
    assert q.visible.all()
    np.testing.assert_allclose(q.at(1), s.xy, atol=2e-5)
    np.testing.assert_allclose(q.at(-1), s.xy, atol=2e-5)
    assert (q.tangent == 0).all()
    x, y, delta = dataset.extract(s, np.eye(4), a.left)
    assert x.shape == (len(s), len(dataset.INPUT))
    assert y.shape == (len(s), 9)
    np.testing.assert_allclose(y[:, 3], s.intensity, atol=0.003)
    assert (np.abs(delta) <= 1).all()


def test_transform_direction_and_calibrated_offset():
    s = samples.surface(recording(), every=3)
    # Camera translating to the right moves the image to the left.
    pose = motion.transform(np.eye(3), [-s.camera.baseline_m, 0.0, 0.0])
    q = projection.project(s, pose)
    xy = q.at(0)
    assert np.isnan(xy[~q.visible]).all()
    np.testing.assert_allclose(
        xy[q.visible, 0], (s.xy[:, 0] - s.d - 4.25)[q.visible], atol=3e-5
    )
    np.testing.assert_allclose(xy[q.visible, 1], s.xy[q.visible, 1], atol=3e-5)
    np.testing.assert_allclose(q.tangent[:, 0], -1, atol=1e-6)


def test_exact_bounded_curve_matches_direct_3d_and_derivative():
    s = samples.surface(recording(), every=2)
    rng = np.random.default_rng(3601)
    for _ in range(10):
        pose = motion.transform(
            cv.Rodrigues(rng.normal(size=3) * 0.1)[0], rng.uniform(-0.3, 0.3, 3)
        )
        q = projection.project(s, pose)
        assert q.visible.sum() > 800
        u = s.subset(q.visible)
        v = q.subset(q.visible)
        for d in (1, -1, rng.uniform(-1, 1, len(v)).astype(np.float32)):
            z = s.camera.axial(u.d + d)
            ray = motion.bearings(s.camera, u.xy)
            points = motion.apply(pose, ray * z[:, None])
            assert (points[:, 2] > 0).all()
            xy = motion.project(s.camera, points)
            np.testing.assert_allclose(v.at(d), xy, atol=6e-5)
            projection.sample(recording().left, v.at(d))
        fd = (v.at(0.03) - v.at(-0.03)) / 0.06
        np.testing.assert_allclose(v.tangent, fd, atol=4e-4, rtol=0.0001)


def test_common_support_and_predictions_are_independent_of_target_pixels():
    a = recording()
    s = samples.surface(a, every=3)
    pose = motion.transform(np.eye(3), [0.24, 0, -0.1])
    q = projection.project(s, pose)
    assert 50 < q.visible.sum() < len(s)
    assert np.isnan(q.at(-1)[~q.visible]).all()
    x, y, d = dataset.extract(s, pose, a.left)
    x2, y2, d2 = dataset.extract(s, pose, 255 - a.left)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(d, d2)
    np.testing.assert_allclose(y + y2, 255, atol=5e-5)
    with pytest.raises(ValueError):
        q.at(1.01)
    with pytest.raises(ValueError):
        q.at(np.nan)


def test_invalid_geometry_and_missing_matches():
    a = recording()
    b = np.zeros_like(a.left)
    s = samples.surface(replace(a, left=b, right=b))
    q = projection.project(s, np.eye(4))
    assert q.at(0).shape == (0, 2) and not q.visible.any()
    s = samples.surface(a, every=4)
    behind = motion.transform(np.eye(3), [0, 0, -1.5])
    assert not projection.project(s, behind).visible.any()
    for value in [np.eye(3), np.diag([-1, 1, 1, 1]), np.eye(4) * np.nan]:
        with pytest.raises(ValueError):
            projection.project(s, value)
    for p in ((-0.1, 6), (4, 95), (np.nan, 8)):
        with pytest.raises(ValueError):
            projection.sample(a.left, np.array([p]))
    for v in (0, True, 50, 2.5):
        with pytest.raises(ValueError):
            samples.surface(a, every=v)


def test_last_step_forecast_never_crosses_gap_or_uses_future():
    def good(k):
        m = np.eye(4)
        m[2, 3] = -0.05 * k
        return dict(reason=None, query_from_source=m.tolist())

    gap = dict(reason="capture_gap", query_from_source=None)
    obs = [good(1), good(2), gap, good(3), good(4)]
    p, q = zip(*conditions.queries(obs), strict=True)
    assert p[0] is p[3] is q[2] is None
    for i in (1, 2, 4):
        np.testing.assert_array_equal(p[i], q[i - 1])
    altered = list(conditions.queries(obs[:4] + [good(9)]))[-1]
    np.testing.assert_array_equal(altered[0], p[-1])
    assert not np.array_equal(altered[1], q[-1])


def test_test_split_cannot_feed_training_data(tmp_path):
    with pytest.raises(ValueError):
        dataset.recipe("test", "a" * 64)
    with pytest.raises(ValueError):
        dataset.build(tmp_path, tmp_path, tmp_path, "test")
