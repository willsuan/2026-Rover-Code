"""Physical regression case and symmetry checks, outside the evaluation pool."""

import numpy as np
from . import wide as W, metric as M, spectrum as S, data, cache


def test_old_local_window_and_reverse_coordinates():
    c, i, j = data.draw(data.SEED, "dev", 218)
    x = data.acquire(c, i, j)
    e = cache.observations(x)
    for a, b in M.grids(e):
        old = S.whiten(a, b)[0]
        full = W.volume(a, b)
        radius = slice(W.HALF - M.RADIUS, W.HALF + M.RADIUS + 1)
        np.testing.assert_allclose(old, full[radius, radius], atol=1e-7)
    rev, q = W.reverse(e)
    both, s = W.reverse(rev)
    np.testing.assert_allclose(q @ s, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(both.rotations, e.rotations, atol=1e-12)
    np.testing.assert_allclose(both.prior, e.prior, atol=1e-12)
    assert np.array_equal(e.pixels, both.pixels)
    assert np.linalg.norm(e.prior - x["truth"]) > 0.50
    check = W.confirm(e, W.proposal(e))
    assert (
        check.reason == ""
        and np.linalg.norm(e.prior + check.delta - x["truth"]) < 0.010
    )


def test_ambiguous_and_remote_peaks_do_not_trigger():
    zeros = np.zeros((2, 2, 120, 192), dtype="u1")
    e = M.Exposure(zeros, np.stack([np.eye(3)] * 2), np.zeros(2), 4)
    assert W.confirm(e, W.proposal(e)).reason == "inside"
    p = W.Proposal(np.array([0.42, 0.05]), 0.04, 0.03, 0.08, False)
    assert W.confirm(e, p).reason == "uncertain"
    assert W.confirm(e, W.replace(p, disagreement=0.001)).reason == "forward"
    assert (
        W.confirm(e, W.replace(p, disagreement=0.001, delta=np.ones(2))).reason
        == "range"
    )
