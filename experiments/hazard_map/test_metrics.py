from types import SimpleNamespace
import numpy as np
import pytest

from . import analytic as a, metrics as m, features as f


def test_packed_geometry_is_independent_across_neighbors():
    values = np.zeros((3, *f.PLAN), bool)
    values[0, -1] = True
    values[2, 0] = True
    for k in (3, 5):
        actual = a.neighborhood(values, k)
        assert not actual[1].any()
        for i in range(3):
            np.testing.assert_array_equal(
                actual[i : i + 1], a.neighborhood(values[i : i + 1], k)
            )
    y = np.stack([values * 0.114, values.astype(float)], 1).astype("f4")
    y[0, 0, -2] = 0.097
    y[0, 1, -2] = 1
    assert not a.original(y)[1:].any() and a.original(y)[0].any()


def test_geometric_recipe_gives_the_same_single_frame_result():
    stack = np.random.default_rng(395).normal(0.1, 0.23, (4, *f.SHAPE)).astype("f2")
    candidates = list(a.candidates(stack))
    assert len(candidates) == 216
    for cfg, expected in candidates[::19]:
        for j in range(len(stack)):
            out, _ = a.apply(stack[j : j + 1], cfg)
            np.testing.assert_array_equal(out[0], expected[j])
    with pytest.raises(ValueError):
        a.fit(SimpleNamespace(spec=dict(part="test")))


def test_boundary_coverage_components_and_no_flat_leakage():
    h = np.zeros((3, *f.PLAN), "f4")
    h[0, 2:5, 10:13] = 0.11
    h[0, 9, 39] = 0.14
    h[1, 5, 39] = 0.13
    hit = np.zeros_like(h, bool)
    hit[0, 2, 10] = True
    hit[2, 31, 37] = True
    data, counts = m.score(h, np.zeros_like(hit), hit, h)
    assert data["iou"] == m.ratio(1, 12)
    assert data["entirely_missed"] == m.ratio(1, 2)
    assert data["missed_components"] == m.ratio(2, 3)
    assert data["false_flat"] == m.ratio(1, 1)
    assert data["recall_edge"] == m.ratio(1, 10)
    assert data["recall_far"] == m.ratio(0, 2)
    assert data["height_mae_m"] == 0
    paired = m.paired(
        {k: counts for k in ("context", "local", "single", "fused", "tuned")},
        samples=291,
    )
    assert paired["context_vs_local.iou"] == dict(value=0.0, interval95=[0.0, 0.0])
    assert paired["context_vs_tuned.far"]["interval95"] is None


def test_empty_scene_has_no_positive_denominator():
    z = np.zeros((1, *f.PLAN), "f4")
    got, _ = m.score(z, z > 0, z > 0, z)
    assert got["iou"]["value"] is None and got["positive_mae_m"] is None
    with pytest.raises(ValueError):
        m.score(z, z > 0, z, z)
