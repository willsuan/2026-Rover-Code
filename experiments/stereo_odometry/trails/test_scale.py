"""Independent patch arithmetic and consistency across faults and resets."""

from dataclasses import replace

import numpy as np
import pytest
from study_io import opencv

from .. import devon
from ..window import capture
from ..window.test_fast import view
from . import scale

backend = pytest.importorskip("_stereo_patch")


def sample(image, x, y):
    # Independent explicit bilinear sampling of each candidate patch.
    ix, iy = int(x), int(y)
    dx, dy = np.float32(x - ix), np.float32(y - iy)
    block = image[iy - 5 : iy + 7, ix - 5 : ix + 7].astype(np.float32)
    # Match the documented 4-bit fixed-point intensity, not cv2's uint8 crop.
    a, b = np.float32(1) - dx, np.float32(1) - dy
    values = (
        (16 * a * b) * block[:-1, :-1]
        + (16 * dx * b) * block[:-1, 1:]
        + (16 * a * dy) * block[1:, :-1]
        + (16 * dx * dy) * block[1:, 1:]
    )
    q = np.floor(values + np.float32(0.5)).astype(float)
    return (q - q.mean()).ravel()


def oracle(im, x, y, span):
    n = min(span, int(x) - 6)
    a = sample(im.left, x, y)
    b = np.stack([sample(im.right, x - i, y) for i in range(n + 1)])
    scores = b @ a / (np.linalg.norm(a) * np.linalg.norm(b, axis=1))
    best = scores.argmax()
    if (
        not 2 <= best < n
        or scores[best] < 0.72
        or (scores[best] - scores[np.abs(np.arange(n + 1) - best) > 2] < 0.055).any()
    ):
        return np.nan
    lo, c, hi = scores[best - 1 : best + 2]
    if 2 * c - lo - hi < 0.015:
        return np.nan
    return best + 0.5 * (hi - lo) / (2 * c - lo - hi)


@pytest.mark.parametrize("span", [12, 32, 128])
def test_four_bit_patches_against_independent_correlation(span):
    im = view(217)
    p = np.random.default_rng(27).uniform([25, 8], [185, 113], (31, 2))
    reference = np.array([oracle(im, x, y, span) for x, y in p])
    actual = backend.disparities(im.left, im.right, p, span, 0.0, False)
    assert np.isfinite(actual).sum() >= 28
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1.0e-12)
    # The continuous variant should peak at exactly the shift on a perfect copy.
    delta = backend.disparities(im.left, im.right, p, span, 0.0, True)
    np.testing.assert_allclose(delta[np.isfinite(delta)], 9.0, rtol=0, atol=1.0e-10)


def test_never_return_spurious_zero_depth_or_repeated_texture_match():
    im = view(218)
    loc = np.array([[140.0, 8.0], [100.5, 50.5]])
    for bad in (np.ones_like(im.left) * 255, np.tile(im.left[:, :8], (1, 24))):
        assert np.isnan(backend.disparities(bad, bad, loc, 128, 0.0, False)).all()
    assert np.isnan(backend.disparities(im.left, im.left, loc, 128, 0.0, False)).all()
    assert np.isnan(backend.disparities(im.left, im.right, loc, 128, -9.0, False)).all()
    border = np.array(
        [
            [np.nan, 6],
            [100, np.inf],
            [10, 10],
            [186.0, 90.0],
            [130.0, 114.0],
            [72.0, -2.0],
        ]
    )
    assert np.isnan(
        backend.disparities(im.left, im.right, border, 128, 0.0, False)
    ).all()
    assert backend.disparities(
        im.left, im.right, np.zeros((0, 2)), 8, 0.0, False
    ).shape == (0,)


def test_wrong_dimensions_and_formats_are_not_silently_converted():
    im = view(83)
    base = [im.left, im.right, np.array([[90.0, 60.0]]), 128, 0.0, False]
    for i, value in [
        (0, im.left[::-1]),
        (0, im.left.astype("f")),
        (1, im.right[:-1]),
        (2, np.zeros((10001, 2))),
        (2, np.zeros((1, 3))),
        (2, np.zeros((3, 2), np.float32)),
        (3, 129),
        (3, 0),
        (4, np.inf),
    ]:
        args = base.copy()
        args[i] = value
        with pytest.raises((ValueError, TypeError)):
            backend.disparities(*args)


def test_original_coordinates_and_exact_cached_correspondence():
    opencv.serial()
    pixels = np.random.default_rng(233).integers(0, 256, devon.CAMERA.shape, np.uint8)
    a = replace(
        view(233), camera=devon.CAMERA, left=pixels, right=np.roll(pixels, -9, axis=1)
    )
    b = replace(a, left=np.roll(a.left, 1, axis=0), right=np.roll(a.right, 1, axis=0))
    c = replace(a, left=np.roll(a.left, 2, axis=0), right=np.roll(a.right, 2, axis=0))
    observer = scale.Observer(scale.Scale(rescue=False))
    u = observer(a, b)
    shared = observer.coarse.previous
    v = observer(b, c)
    assert len(u) > 8 and shared.hits > 0
    t = {}
    for key, d in zip(u.next_left, u.next_disparity, strict=True):
        t[tuple(key)] = d
    pairs = [
        (t[tuple(key)], d)
        for key, d in zip(v.left, v.disparity, strict=True)
        if tuple(key) in t
    ]
    assert len(pairs) > 5 and all(x == y for x, y in pairs)
    assert 8.9 < np.median(u.disparity) < 9.1
    # Re-extracting the pixels from a fresh instance must agree.
    np.testing.assert_array_equal(
        capture.pack(scale.Observer(scale.Scale(rescue=False))(b, c)), capture.pack(v)
    )


def test_fallback_is_counted_and_empty_views_stay_unsupported():
    opencv.serial()
    a = view(35)
    blank = replace(a, left=np.zeros_like(a.left), right=np.zeros_like(a.right))
    detector = scale.Observer()
    assert not len(detector(a, blank))
    assert detector.attempts == 1 and detector.substitutions == 0
    reader = scale.Reader(a.camera)
    assert reader.update(0, 1_000_000, a).reason == "initial"
    assert not reader.update(1, 101_000_000, blank).accepted
    assert reader.attempts == 1
    assert reader.update(2, loss="missing").reason == "missing"
    assert reader.update(3, 301_000_000, a).reason == "restart"
    assert reader.update(4, 3_302_000_000, a).reason == "capture_gap"
    assert reader.attempts == 1
    with pytest.raises(ValueError):
        reader.update(6, 3_402_000_000, a)
    with pytest.raises(ValueError, match="aborted"):
        reader.update(5, 3_402_000_000, a)


def test_invalid_configuration():
    for args in [
        dict(ratio=0.0),
        dict(ratio=np.nan),
        dict(budget=99),
        dict(accurate=1),
        dict(interpolate=None),
        dict(rescue="no"),
    ]:
        with pytest.raises(ValueError):
            scale.Scale(**args)
