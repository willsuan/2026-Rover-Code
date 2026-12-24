"""Uncertainty must cover a complete set of windows, not individual points."""

from dataclasses import replace
import numpy as np
import pytest
from . import bands as B, capture as A, evaluate as E, data as D


def test_late_change_does_not_cross_a_forecast_boundary():
    raw = {
        k: np.zeros((1, 50, *size), "f4")
        for k, size in (
            ("ground", (20,)),
            ("raw", (3,)),
            ("images", (4, 14)),
            ("quality", (8,)),
        )
    }
    raw["raw"][..., :2] = 0.4
    model = A.P.load()
    base = A.freeze(raw, model)
    raw["raw"][0, 20, -1] = 0.18
    updated = A.freeze(raw, model)
    for name in ("recurrent", "identified"):
        np.testing.assert_array_equal(base[name][:, 0], updated[name][:, 0])
        assert np.any(base[name][:, 1] != updated[name][:, 1])
    np.testing.assert_array_equal(base["evidence"][:, :20], updated["evidence"][:, :20])


def test_small_group_declines():
    for n in (1, 17, 18):
        assert B.order_statistic(np.arange(n)) is None
    assert B.order_statistic(np.arange(19)) == 18.0
    assert B.order_statistic(np.arange(128)) == 122.0
    with pytest.raises(ValueError):
        B.order_statistic([0.2, np.nan])
    with pytest.raises(ValueError):
        B.order_statistic([0.2, -0.1])


def test_simultaneous_radii_catch_single_misses():
    e = np.zeros((80, 4, 11, 20))
    s = np.full_like(e, 0.002)
    e[:, 0, 0, 0] = 0.001
    e[-8:, 3, 7, -1] = 0.008
    e[-1, 1, 1, 2] = 0.1
    # With twenty fixtures per group ceil(.95 * 21) is the maximum.
    assert B.cutoff(E.groups(e[-40:], s[-40:])) == 50.0
    groups = E.groups(e, s)
    k = B.cutoff(groups)
    assert k == 4.0
    report = B.coverage(e, s, k)
    assert report["simultaneous"] == 79 / 80
    assert report["individual"] > 0.999
    assert report["mean_prefix_ms"] == 2000.0
    assert report["over_radius_in_prefix"] == 1
    assert B.coverage(e, s, None) is None
    assert B.cutoff([groups[0], (e[:4], s[:4])]) is None


def test_radius_cannot_reenter_prefix_or_permit_empty_data():
    e = np.zeros((2, 1, 1, 20))
    s = np.full_like(e, 0.08)
    s[0, 0, 0, 3] = 0.09
    s[1, 0, 0, 0] = 0.1
    result = B.coverage(e, s, 1.0)
    assert result["no_prefix"] == 1 and result["mean_prefix_ms"] == 150
    with pytest.raises(ValueError):
        B.coverage(e, np.zeros_like(e), 1.0)
    with pytest.raises(ValueError):
        B.coverage(e, s, np.nan)
    with pytest.raises(ValueError):
        B.matrix(e[:0], s[:0])


def test_statistical_unit_is_physical_drive():
    a = np.zeros((2, 4, 11, 20))
    b = a.copy()
    b[0] = 1.0
    assert B.summary(b)["mean_m"] == 0.5
    assert B.summary(b)["n"] == 2
    assert B.summary(b)["over_250mm"] == 44
    v = B.comparison(a, b)
    assert v["lower"] == 1 and v["interval95_m"] == [-1.0, 0.0]
    with pytest.raises(ValueError):
        B.comparison(a, b[:1])


def panel():
    x = {k: np.zeros((2, *shape), "f4") for k, shape in A.SCHEMA.items()}
    return A.Panel(x, ("a", "b"), ("x", "y"), {"fixture": "test"}, {"part": "id"})


def test_group_matching():
    p = panel()
    partner = replace(p, photos=("u", "v"))
    A.match([p, partner])
    with pytest.raises(ValueError):
        A.match([p, p])
    with pytest.raises(ValueError):
        A.match([p, replace(partner, drives=("a", "c"))])
    with pytest.raises(ValueError):
        A.separate(p, partner)
    with pytest.raises(ValueError):
        D.keys([p, partner])
    with pytest.raises(ValueError):
        E.merged([p, partner])
    assert len(p.take(slice(None, 1))) == 1


def test_interleaving_meter_checks():
    p = panel()
    A.check(p.arrays, 2)
    p.arrays["evidence"][0, 6, 18] = 0.2
    with pytest.raises(ValueError, match="evidence flags"):
        A.check(p.arrays, 2)
    p.arrays["evidence"][0, 6, 17] = 1
    p.arrays["requests"][0, 6, 1] = 0.8
    with pytest.raises(ValueError, match="unmatched"):
        A.check(p.arrays, 2)


def test_all_definitions_keep_held_data_out_of_fitting():
    assert not set(A.FIT) & set(A.DEV)
    assert not set(A.CAL) & set((*A.FIT, *A.DEV))
    comparisons = [k for k in A.PARTS if k.startswith("test") or k == "ordinary"]
    assert set(A.PARTS) == set((*A.FIT, *A.DEV, *A.CAL, *comparisons))
    assert len(comparisons) == 17
    assert not set(comparisons) & set((*A.FIT, *A.DEV, *A.CAL))
