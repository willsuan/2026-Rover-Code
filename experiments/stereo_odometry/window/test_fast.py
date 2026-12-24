"""Numerical, timing and state checks on the accelerated correspondence search."""

from dataclasses import replace
import math

import numpy as np
import pytest

from stereo_quality.data import Stereo, Images
from study_io import opencv
from .. import descriptors, sparse
from . import capture, fast, match_audit as audit


def rows(seed, n=260):
    a = np.random.default_rng(seed).uniform(-1, 1, (n, 128)).astype("f4")
    return a / np.linalg.norm(a, axis=1)[:, None]


def same(a, b):
    exact = audit.packed(fast.neighbors(a, b, False))
    quick = audit.packed(fast.neighbors(a, b))
    np.testing.assert_array_equal(quick, exact)


def test_repeated_and_indistinguishable():
    opencv.serial()
    a = rows(4)
    b = rows(5)
    b[:3] = a[0]
    b[3] = a[1] + np.float32(1.0e-7)
    b[4] = a[1] - np.float32(1.0e-7)
    m = fast.neighbor_mask(a, b)
    assert m[0, :3].all() and m[1, 3:5].all()
    assert m.mean() < 0.1
    same(a, b)


@pytest.mark.parametrize("ratio", [0.77999, 0.78, 0.78001])
def test_ratio_threshold(ratio):
    a = rows(628)
    b = rows(629)
    a[0] = 0
    a[0, 0] = 1
    for i, d in enumerate((ratio * 0.5, 0.5)):
        b[i] = 0
        b[i, 0] = 1 - d * d / 2
        b[i, 1] = math.sqrt(1 - float(b[i, 0]) ** 2)
    same(a, b)


def test_full_search_for_off_norm_or_small_set():
    a, b = rows(14), rows(15)
    assert fast.neighbor_mask(a, b[:62]) is None
    b[10] = 0
    assert fast.neighbor_mask(a, b) is None
    same(a, b)


def view(seed):
    cam = Stereo(192, 120, 110.0, 95.0, 59.0, 0.0, 0.12, 32)
    p = np.random.default_rng(seed).integers(0, 256, (cam.height, cam.width), np.uint8)
    return Images(cam, p, np.roll(p, -9, axis=1))


def test_invalid_disparity_cached_only_on_its_own_image(monkeypatch):
    img = view(115)
    calls = []

    def disparity(im, p):
        calls.append((im, len(p)))
        return np.full(len(p), np.nan)

    monkeypatch.setattr(sparse, "disparities", disparity)
    d = descriptors.Recovery()
    data = fast.Frame(img, d, 400)
    ind = np.array([2, 7, 11])
    assert np.isnan(data.disparity(ind)).all()
    assert np.isnan(data.disparity(ind)).all()
    assert data.hits == 3 and data.queries == 6 and len(calls) == 1
    other = fast.Frame(view(115), d, 400)
    other.disparity(ind)
    assert len(calls) == 2


def test_interleaved_recovery_restarts_and_order():
    ref = descriptors.Recovery()
    quick = fast.Recovery()
    a = view(14)
    b = Images(a.camera, np.roll(a.left, 2, axis=0), np.roll(a.right, 2, axis=0))
    c = view(16)
    blank = Images(a.camera, np.zeros_like(a.left), np.zeros_like(a.right))
    for t, u, budget in (
        (a, b, 160),
        (b, a, 160),
        (a, b, 250),
        (a, c, 250),
        (c, blank, 250),
        (blank, c, 250),
    ):
        expected = ref(t, u, budget=budget)
        result = quick(t, u, budget=budget)
        audit.compare(capture.pack(result), capture.pack(expected))
        assert quick.previous.view is u and quick.previous.budget == budget
    with pytest.raises(ValueError):
        quick(a, replace(b, camera=replace(b.camera, offset_px=1.0)))


def test_match_attestation_includes_missing_views_and_rejects_changes():
    a = view(16)
    b = Images(a.camera, np.roll(a.left, 2, axis=0), np.roll(a.right, 2, axis=0))
    first = descriptors.Recovery()(a, b)
    blank = capture.unpack(np.empty((0, 7)))
    pairs = [
        capture.Pair(1, 100000, first, {}),
        capture.Pair(
            2, capture.GAP + 1, blank, dict(accepted=False, reason="capture_gap")
        ),
    ]
    frames = [(0, 150000, a), (1, 250000, b), (2, 250001 + capture.GAP, a)]
    doc, t = audit.audit(frames, pairs)
    assert doc["counts"]["tracks"] == len(first) > 15 and doc["rows"][-1]["gap"]
    assert t[0]["search_full"] > 0 and t[0]["search_fast"] > 0
    with pytest.raises(ValueError, match="difference"):
        audit.audit(frames, [replace(pairs[0], tracks=blank), pairs[1]])
    with pytest.raises(ValueError, match="order"):
        audit.audit(frames, [pairs[0], replace(pairs[1], duration=100)])
