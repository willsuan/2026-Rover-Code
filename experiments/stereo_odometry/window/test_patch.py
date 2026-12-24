"""Refinement is local to one pair and cannot manufacture stereo support."""

import cv2
import numpy as np
import pytest

from .. import devon as D
from . import measure as R, patch


def textured(a, b, blank=False):
    rng = np.random.default_rng(981)
    left = cv2.GaussianBlur(
        rng.integers(0, 256, D.CAMERA.shape, dtype="u1"), (5, 5), 0.95
    )
    if blank:
        left.fill(122)
    h = np.array([[1 - a, -b, -11.53], [0.0, 1.0, 0.25]])
    right = cv2.warpAffine(left, h, (512, 384), flags=cv2.INTER_CUBIC)
    xy = rng.uniform([110, 40], [450, 325], (200, 2))
    return D.Images(D.CAMERA, left, right), xy, 11.53 + xy[:, 0] * a + xy[:, 1] * b


@pytest.mark.parametrize("a,b", [(0.0, 0.0), (0.03, 0.08)])
def test_known_plane_and_vertical_displacement(a, b):
    pair, p, d = textured(a, b)
    for fun, arg in (
        (patch.estimate, patch.Surface(pair)),
        (patch.bidirectional, pair),
    ):
        new, dy, used = fun(arg, p, d + 0.3)
        assert used.mean() > 0.90
        assert np.median(abs(dy - 0.25)) < 0.07
        assert np.median(abs(new - d)) < (0.05 if fun == patch.estimate else 0.10)


def test_empty_texture_and_unknown_range():
    pair, p, d = textured(0.0, 0.0, blank=True)
    d[1::2] = np.nan
    r = R.Frame(pair)
    out, count, _ = r.evaluate(p, d)
    assert count == len(d) // 2 and not np.any(out[:, :, 1:])
    for j in range(2):
        np.testing.assert_array_equal(out[:, j, 0], d)
    assert r.evaluate(p, d)[1] == 0


def test_shared_measurement_once_even_with_order_changes():
    pair, p, d = textured(0.03, 0.08)
    r = R.Frame(pair)
    before, n, _ = r.evaluate(p, d)
    assert n == len(p)
    after, n, _ = r.evaluate(p[::-1], d[::-1])
    assert n == 0
    np.testing.assert_array_equal(before, after[::-1])
    with pytest.raises(ValueError, match="changed depth"):
        r.evaluate(p, d + 1)


def test_reject_border_in_both_methods():
    pair, p, d = textured(0.0, 0.0)
    p[:, 0] = 7.0
    out, _, _ = R.Frame(pair).evaluate(p, d)
    assert not out[:, :, 2].any()
