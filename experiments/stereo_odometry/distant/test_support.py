"""Synthetic correspondence tests against known signed disparities and travel."""

import cv2
import numpy as np
import pytest

from stereo_quality.data import Images
from study_io import opencv

from . import probe, support


def texture():
    rng = np.random.default_rng(982)
    raw = rng.integers(20, 235, size=(384, 512), dtype="u1")
    return cv2.GaussianBlur(raw, (5, 5), 0.8)


def pair(image, disparity):
    return Images(support.C, image, np.roll(image, -disparity, axis=1))


def test_stereo_registration_is_signed_and_reciprocal():
    opencv.serial()
    base = texture()
    for d in (-1, 0, 1, 3, 17, 97):
        stereo = pair(base, d)
        estimate, peak, curve = support.correlation(stereo.left, stereo.right, 245, 150)
        assert estimate == pytest.approx(d, abs=0.06) and peak > 0.99 and curve > 0.05
        assert support.reciprocal(stereo, 245, 150, estimate)
    assert support.correlation(base, np.zeros_like(base), 245, 150) is None


def test_near_zero_and_metric_disparities_have_independent_angular_support():
    opencv.serial()
    base = texture()
    step = np.eye(4)
    step[0, 3] = support.C.baseline_m
    for d in (0, 3):
        a = pair(base, d)
        b = pair(np.roll(base, -d, axis=1), d)
        tracks, row = support.observe(a, b, step)
        assert len(tracks) > 80 and row["spread"] >= 4
        assert np.median(abs(tracks.disparity - d)) < 0.03
        assert np.median(abs(tracks.current[:, 0] - tracks.anchor[:, 0] + d)) < 0.02
    blank = pair(np.full_like(base, 120), 0)
    assert not len(support.observe(blank, blank, step)[0])


def test_anchor_displacement_resets_on_a_gap():
    motion = np.eye(4)
    motion[2, 3] = 0.4
    rows = [
        dict(accepted=i not in (0, 2), transform=motion.tolist()) for i in range(12)
    ]
    count, anchors = probe.segments(rows, 1.5)
    assert count == 2
    assert [(a, b) for a, b, _ in anchors] == [(2, 6), (6, 10)]
    assert all(t[2, 3] == pytest.approx(1.6) for _, _, t in anchors)
