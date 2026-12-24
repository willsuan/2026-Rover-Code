"""The numerical contract includes decisions, refusals and cache identity."""

import cv2
import numpy as np
import pytest
from ground_motion import rig_check as R
from . import accelerated as A, bundle, data, cache, observer, wide, compete

fast = pytest.importorskip("_ground_alignment")


def test_plane_maps_and_weighted_system():
    rng = np.random.default_rng(394351)
    q = np.array([0.1, 0.31, 5.2, -0.1, 1.04, 1.5])
    a, b = (R.channels(v, 1.4) for v in rng.integers(0, 256, (2, 120, 192), dtype="u1"))
    u, v, *_ = R.grid()
    d, _, _ = R.warp(q)
    left, right = fast.plane_maps(q)
    np.testing.assert_array_equal(
        left[:, 0], np.stack([u + 0.5 * d, v - 0.5 * q[3]], axis=1).astype("f4")
    )
    np.testing.assert_array_equal(
        right[:, 0], np.stack([u - 0.5 * d, v + 0.5 * q[3]], axis=1).astype("f4")
    )
    x = cv2.remap(a, left, None, cv2.INTER_LINEAR)
    y = cv2.remap(b, right, None, cv2.INTER_LINEAR)
    diff, J, values = R.jacobian(a, b, q)
    for tiled in (False, True):
        for scale in (3.0, 7.0):
            g, r, t, sd, med, m = fast.plane_step(q, x, y, scale, tiled, True)
            w = 1 / (1 + (diff / scale) ** 2)
            if tiled:
                w = R.reweight(w, diff, J[:, 2], scale)
            np.testing.assert_allclose(g, (J.T * w) @ J, rtol=1e-11, atol=1e-8)
            np.testing.assert_allclose(r, J.T @ (w * diff), rtol=1e-11, atol=1e-8)
            np.testing.assert_allclose(t, J[:, 2:4].T @ J[:, 2:4] / len(J), rtol=1e-11)
            np.testing.assert_allclose(
                [sd, med, m], [values.std(), np.median(abs(diff)), w.mean()], rtol=1e-12
            )
    for wrong in (x[:, 0], x[::-1], x.astype(float), np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            fast.plane_step(q, wrong, y, 3.0, True, False)
    for invalid in (
        q.astype("f4"),
        q[:5],
        q * np.nan,
        q[::-1],
        q + [0, 0, 100, 0, 0, 0],
    ):
        with pytest.raises(ValueError):
            fast.plane_maps(invalid)


@pytest.mark.parametrize(
    "k,i",
    [
        ("test", 17),
        ("dev", 218),
        ("soft", 8),
        ("blank", 18),
        ("mount", 1),
        ("bands", 86),
        ("bands", 367),
    ],
)
def test_same_decision_and_cache_binding(k, i):
    e = cache.observations(data.acquire(*data.draw(data.SEED, k, i)))
    reader = bundle.load()
    expected = observer.estimate(e, reader.method, reader)
    extra = wide.confirm(e, wide.proposal(e))
    consent = compete.decide(e)
    first = A.prepare(e.pixels[0], e.rotations[0])
    assert not first.pixels.flags.writeable and not first.orientation.flags.writeable
    for f in (A.estimate(e, reader), A.estimate(e, reader, first)):
        assert f.projection == expected.projection
        np.testing.assert_allclose(f.selected, expected.correction, atol=1e-7, rtol=0)
        assert f.wide_reason == extra.reason and f.retained_reason == consent.reason
        for actual, decision in ((f.checked, extra), (f.retained, consent)):
            np.testing.assert_allclose(
                actual,
                expected.correction if decision.delta is None else decision.delta,
                atol=1e-7,
                rtol=0,
            )
    e.pixels[0, 0, 1, 2] ^= 1
    with pytest.raises(ValueError, match="different first"):
        A.estimate(e, reader, first)


def test_no_bad_prior_before_prepare():
    with pytest.raises(ValueError):
        A.prepare(np.zeros((2, 120, 192), dtype="u1"), np.ones((3, 3)))
    with pytest.raises(ValueError):
        A.prepare(np.zeros((2, 120, 192)), np.eye(3))
