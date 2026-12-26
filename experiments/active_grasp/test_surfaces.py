"""Independent synthetic target masks and per-scene weighting."""

from types import SimpleNamespace

import numpy as np
from . import surfaces as S


def test_barrier_mask_excludes_tool_and_background():
    q = SimpleNamespace(origin=1.0, floor=np.ones((13, 13)))
    clean = np.ones((13, 13))
    clean[6, 8] -= 0.032
    visible = clean.copy()
    visible[6, 6] -= 0.006
    visible[6, 5] -= 0.002
    truth, area = S.regions(q, visible, clean, 0.006)
    assert area["block_top"].sum() == 1 and area["block_top"][6, 6]
    assert not area["nearby_table"][6, 8] and not area["nearby_table"][6, 5]
    assert np.allclose(truth[area["nearby_table"]], 0.0)


def test_surface_comparisons_weight_each_supported_scene_once():
    rows = []
    for n, err in ((0, 0), (100, 0), (1, 16)):
        totals = np.zeros((len(S.CONDITIONS), len(S.REGIONS), len(S.METHODS), 3))
        totals[..., 0] = n * err
        rows.append(dict(counts={k: [100, n] for k in S.REGIONS}, total=totals))
    r = S.describe(rows)["block_top"]
    assert (r["scenes"], r["visible"], r["matched"]) == (2, 300, 101)
    assert r["conditions"]["nominal"]["methods"]["point"]["mse_mm2"] == 8.0
