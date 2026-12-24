"""Spatial, sampling and evidence invariants for the low obstacle experiment."""

from collections import Counter
import math
import numpy as np
import pytest
from . import geometry as G, reference as L, archive as A, data as D


def test_coordinates_and_rotations():
    f = G.Basis(-1.22, 0.8, math.pi / 5)
    a, b = f.coordinates(*f.table(G.X, G.Y))
    np.testing.assert_allclose(a, G.X, atol=1e-12)
    np.testing.assert_allclose(b, G.Y, atol=1e-12)
    center = G.mask(f, f)
    np.testing.assert_array_equal(
        center[abs(abs(G.Y) - 0.050) > 1e-6],
        ((abs(G.X) < 0.028) & (abs(G.Y) > 0.021) & (abs(G.Y) < 0.050))[
            abs(abs(G.Y) - 0.050) > 1e-6
        ],
    )
    assert not G.mask(f, G.Basis(f.x - 1.0, f.y, f.angle)).any()


def test_separation_on_second_box_axes():
    a = L.Box(G.Basis(0.0, 0.0, 0.0), 0.022, 0.015)
    b = L.Box(G.Basis(0.026, 0.021, -math.pi / 4), 0.012, 0.003)
    assert not a.apart(b)
    assert b.apart(a) and not a.overlaps(b) and not b.overlaps(a)


def test_corner_counts_as_overlap():
    f = G.Basis(0.0, 0.0, 0.0)
    box = L.Box(G.Basis(0.026, 0.046, 0.0), 0.004, 0.003)
    assert L.hit([box], f)
    assert not L.hit([box], G.Basis(-0.00001, 0.0, 0.0))
    assert not L.hit([], f)
    with pytest.raises(ValueError):
        L.Box(f, 0.02, -0.01)


def test_target_fraction_and_union():
    f = G.Basis(0.0, 0.0, 0.0)
    small = L.Box(G.Basis(0.001, 0.002, 0.0), 0.001, 0.002)
    y = L.target([small, small], f)
    assert y.sum() == 8
    assert y[16, 22] == 8
    assert not L.target([], f).any()


def background(z=0.002):
    u, v = np.meshgrid(np.linspace(-0.2, 0.2, 20), np.linspace(0.09, 0.15, 10))
    return np.column_stack([u.ravel(), v.ravel(), np.full(u.size, z)])


def test_raster_motion_bias_excess_and_absent_bins():
    f = G.Basis(0.5, 0.083, 0.0)
    raw = G.raster(
        np.vstack([background(), [[0.002, 0.003, 0.002], [0.003, 0.003, 0.012]]]), f
    )
    assert raw.dtype == np.float32 and raw[0].sum() == 2
    np.testing.assert_allclose(
        raw[:, 16, 22], [2, 0.5, 1, 0.5, 0.5, 0.5, 0, 0.5], atol=1e-5
    )
    assert np.count_nonzero(raw[:, 17]) == 0
    with pytest.raises(ValueError, match="support plane"):
        G.raster(background(0.006), f)
    with pytest.raises(ValueError, match="background"):
        G.raster(background()[:80], f)
    with pytest.raises(ValueError, match="bad cloud"):
        G.raster(np.full((20, 3), np.nan), f)


def test_summed_area_exact_patch():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(9, 12))
    direct = np.array(
        [[a[i : i + 3, j : j + 3].sum() for j in range(10)] for i in range(7)]
    )
    np.testing.assert_allclose(G.window(a), direct, atol=1e-12)


def test_cluster_against_spike_and_missing():
    f = G.Basis(0.5, 0.083, 0.0)
    area = G.mask(f, f)
    a = np.zeros((2, 8, 32, 44), "f4")
    with pytest.raises(ValueError):
        G.statistic(a, area)
    a[:, 0] = 1
    a[:, 7, 23, 24] = 0.8
    isolated = G.statistic(a, area)
    a[:, 7, 22:25, 23:26] = 0.8
    assert G.statistic(a, area) > isolated * 5
    a[:, 0, 23, 24] = -1
    with pytest.raises(ValueError):
        G.statistic(a, area)


def test_cohorts_are_disjoint_and_balanced():
    seeds = set()
    for pilot in (False, True):
        for split in A.SIZES:
            seen = Counter()
            for i in range(A.count(split, pilot)):
                scene, windows = A.fixture(split, i, pilot=pilot)
                assert scene.seed not in seeds and scene.seed != 49560006
                seeds.add(scene.seed)
                seen[(scene.case, scene.style, windows)] += 1
            if not pilot and split in (*A.FIT, "dev"):
                assert len(seen) == 8 * 6 * 2 and len(set(seen.values())) == 1
            if split == "cal":
                assert {v[0] for v in seen} == {"empty"}
                assert {v[2] for v in seen} == {(5, 9)}
    with pytest.raises(ValueError):
        A.fixture("dev", A.SIZES["dev"])
    with pytest.raises(ValueError):
        D.load(None, ("dev", "test"))
    with pytest.raises(ValueError):
        D.load(None, ("fit0", "fit0"))


@pytest.mark.parametrize("field", ("coverage", "conflict", "scores", "valid", "inputs"))
def test_corrupt_or_orphan_labels(field):
    x = dict(
        inputs=np.zeros((1, 1, 2, 8, 32, 44), "f4"),
        coverage=np.zeros((1, 1, 32, 44), "u1"),
        valid=np.zeros((1, 1), "u1"),
        scores=np.zeros((1, 1, 9, 2), "f4"),
        conflict=np.zeros((1, 1, 9), "u1"),
    )
    A.check(x, 1, 1)
    x[field].flat[0] = 2 if field == "valid" else 1
    with pytest.raises(ValueError):
        A.check(x, 1, 1)
