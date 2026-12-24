from __future__ import annotations

import numpy as np
import pytest

from stereo_odometry.motion import apply, transform
from . import align, samples
from .test_geometry import recording


def test_brightness_pose_jacobian_against_small_rotations():
    im = recording()
    x = np.array([[0.05, 0.11, 2.5], [-0.11, -0.2, 1.5], [0.3, 0.215, 2.25]])
    _, j = align.derivatives(im.camera, im.left, x)

    def value(delta):
        pose = align.update(np.eye(4), delta)
        return align.derivatives(im.camera, im.left, apply(pose, x))[0]

    eps = 1e-7
    fd = np.column_stack(
        [(value(eps * t) - value(-eps * t)) / (eps * 2) for t in np.eye(6)]
    )
    np.testing.assert_allclose(j, fd, rtol=1e-6, atol=2e-5)


def test_subpixel_correction_preserves_transform_direction():
    im = recording()
    s = samples.surface(im, every=3)
    for shift in (0.001, -0.005, 0.007):
        start = transform(np.eye(3), [shift, 0, 0])
        result = align.align(s, start, im.left)
        assert result.reason == "refined" and result.reduction > 0.99
        np.testing.assert_allclose(result.query_from_source, np.eye(4), atol=1e-5)
        assert start[0, 3] == shift


def test_insufficient_or_irrelevant_evidence_retains_original_pose():
    im = recording()
    s = samples.surface(im, every=3)
    start = transform(np.eye(3), [0.002, 0, 0])
    for f, a in (
        (im.left, s.subset(slice(8))),
        (im.left, s.subset(s.xy[:, 0] < 30)),
        (np.full_like(im.left, 124), s),
        (recording(177).left, s),
    ):
        result = align.align(a, start, f)
        assert result.reason != "refined"
        assert result.reduction == 0
        np.testing.assert_array_equal(result.query_from_source, start)


def test_alignment_rejects_invalid_pose_and_image():
    im = recording()
    s = samples.surface(im, every=3)
    with pytest.raises(ValueError):
        align.align(s, np.diag([-1, 1, 1, 1]), im.left)
    with pytest.raises(ValueError):
        align.align(s, np.eye(4), im.left.astype(float))
    with pytest.raises(ValueError):
        align.align(s, np.eye(4), im.left[:2])
    with pytest.raises(ValueError):
        align.derivatives(im.camera, im.left, np.array([[1, 0, 0]]))


def test_trajectory_keeps_missing_motion_and_survey_out_of_solver():
    from types import SimpleNamespace
    from . import conditions, predict, track

    f = recording()
    rows = [
        dict(index=k, dt_us=1, reason=None, query_from_source=np.eye(4).tolist())
        for k in range(4)
    ]
    rows[1].update(reason="capture_gap", query_from_source=None, dt_us=3_000_001)
    frames = ((j, f, p, m, f) for j, (p, m) in enumerate(conditions.queries(rows)))
    brain = SimpleNamespace(predict=lambda x: predict.conventional(x, 0))
    brain.forecast = lambda s, q: brain.predict(np.column_stack((s.features, q.motion)))
    records = track.estimate(
        frames, rows, dict.fromkeys(("linear", "appearance", "full"), brain)
    )
    stamps = np.cumsum([0, *[r["dt_us"] for r in rows]])

    def comparison():
        return track.report(records, np.eye(3), np.zeros((5, 3)), stamps, [])

    scores = comparison()
    for arm in track.ARMS:
        assert scores[arm]["visual"]["accepted"] == 3
        assert scores[arm]["visual"]["end_error_m"] is None
        assert scores[arm]["tilt"] is None
    records[1]["methods"]["full"]["accepted"] = True
    with pytest.raises(ValueError, match="coverage"):
        comparison()
