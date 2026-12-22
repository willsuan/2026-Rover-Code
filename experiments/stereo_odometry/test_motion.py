from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from stereo_quality.data import Images
from .sparse import match
from .motion import Lost, bearings, transform, solve
from .refine import jacobian

from .perturb import CAM, synthetic


def test_intrinsic_and_inverse_depth_derivatives():
    points, pose = synthetic(n=19)
    rays = bearings(CAM, points.left)
    inverse = points.disparity / (CAM.f_px * CAM.baseline_m)
    base, j, depth = jacobian(CAM, rays, inverse, pose)
    np.testing.assert_allclose(base[:, :2], points.next_left, atol=1e-10)
    np.testing.assert_allclose(base[:, 2], points.next_disparity, atol=1e-10)
    eps = 1.0e-6
    for k in range(7):
        delta = np.eye(7)[k] * eps

        def shifted(d):
            candidate = transform(cv.Rodrigues(d[3:6])[0], d[:3]) @ pose
            return jacobian(CAM, rays, inverse + d[6], candidate)[0]

        numerical = (shifted(delta) - shifted(-delta)) / (2 * eps)
        np.testing.assert_allclose(
            numerical, depth if k == 6 else j[:, :, k], atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("solver", ["pnp", "stereo"])
def test_pose_direction_and_outliers(solver):
    tracks, pose = synthetic()
    tracks.next_left[:40] += np.array([38.0, -17.0])
    tracks.next_disparity[45:72] = np.nan
    result = solve(CAM, tracks, solver)
    np.testing.assert_allclose(result.current_from_previous, pose, atol=1.0e-6)
    np.testing.assert_allclose(
        result.previous_from_current @ pose, np.eye(4), atol=1.0e-6
    )
    assert result.inliers == len(tracks) - 40
    assert result.stereo_inliers == result.inliers - 27
    assert result.cells >= 9


def test_metric_translation_on_four_raw_views():
    a = cv.GaussianBlur(
        np.random.default_rng(227).integers(0, 256, (384, 512), np.uint8), (5, 5), 0.95
    )

    def shift(i):
        return np.roll(a, -i, axis=1)

    feat = match(Images(CAM, a, shift(20)), Images(CAM, shift(7), shift(27)))
    assert len(feat) > 250
    assert np.median(np.abs(feat.disparity - 20)) < 0.04
    for key in ("pnp", "stereo"):
        pose = solve(CAM, feat, key)
        np.testing.assert_allclose(
            pose.previous_from_current[:3, 3], [0.042, 0.0, 0.0], atol=0.0004
        )
    with pytest.raises(ValueError, match="camera_changed"):
        match(Images(CAM, a, a), Images(replace(CAM, baseline_m=0.25), a, a))


def test_unknown_scale_and_missing_texture():
    data, _ = synthetic()
    data.next_disparity.fill(np.nan)
    with pytest.raises(Lost, match="insufficient_second_view"):
        solve(CAM, data)
    data.disparity[1] = 0.0
    with pytest.raises(Lost, match="invalid_scale"):
        solve(CAM, data)
    flat = np.zeros(CAM.shape, np.uint8)
    empty = match(Images(CAM, flat, flat), Images(CAM, flat, flat))
    with pytest.raises(Lost, match="insufficient_tracks"):
        solve(CAM, empty)


def test_refinement_under_measurement_noise():
    results = []
    for i in range(12):
        data, truth = synthetic(96142 + i, noise=0.24)
        deltas = []
        for method in ("pnp", "stereo"):
            got = solve(CAM, data, method)
            diff = got.previous_from_current @ truth
            deltas.append(np.linalg.norm(diff[:3, 3]))
            assert np.linalg.norm(cv.Rodrigues(diff[:3, :3])[0]) < 0.004
        results.append(deltas)
    assert np.percentile(results, 95) < 0.007


@pytest.mark.parametrize("selective", [False, True])
def test_descriptor_recovery_with_symmetric_input(selective):
    from .descriptors import Recovery

    a = cv.GaussianBlur(
        np.random.default_rng(3197).integers(0, 256, CAM.shape, np.uint8), (5, 5), 1.0
    )

    def pair(x):
        return Images(CAM, np.roll(a, -x, axis=1), np.roll(a, -x - 23, axis=1))

    engine = Recovery(selective=selective)
    sequence = [pair(x) for x in (0, 18, 32)]
    for j, shift in enumerate((18, 14)):
        tracks = engine(sequence[j], sequence[j + 1])
        result = solve(CAM, tracks, "stereo")
        assert abs(result.previous_from_current[0, 3] - 0.12 * shift / 23) < 0.001
    assert sum(engine.counts.values()) == 2
    blank = Images(CAM, np.zeros_like(a), np.zeros_like(a))
    assert not len(engine(sequence[-1], blank))
