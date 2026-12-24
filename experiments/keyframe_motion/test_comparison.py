"""Paired comparisons never multiply the independent sample by the view count."""

from __future__ import annotations
import numpy as np
import pytest

from . import comparison as B, quality as Q


def cases():
    rows = []
    for group in ("hard", "random", "ordinary"):
        for i in range(2):
            key = group + str(i)
            views = ["normal"] if group == "ordinary" else [*B.VIEWS, "gap"]
            if group != "ordinary" and not i:
                views += ["blind", "raised"]
            for view in views:
                rows.append(
                    dict(
                        group=group,
                        physics=key,
                        motion=key,
                        seed=23,
                        draw=i,
                        appearance=view,
                    )
                )
    return rows


def test_bootstrap_resamples_whole_motion_and_counts_individual_losses():
    rows = cases()
    n = len(rows)
    idx = B.paired(rows)
    assert idx["hard"].shape == (2, 4)
    end = np.zeros((n, 2))
    end[idx["hard"][0, 0], 0] = 0.40
    end[idx["hard"][1, 1], 0] = 0.20
    end[idx["hard"][1, 2], 1] = 0.25
    mask = np.zeros(n, bool)
    v = np.full(n, 0.08)
    evidence = Q.Features(np.zeros((n, len(Q.FIELDS))), mask, mask, mask)
    x = B.summarize_all(
        rows, end, end, ["winner", "targeted"], "winner", dict(scaled=v), evidence
    )
    hard = x["hard"]
    assert hard["motions"] == 2 and hard["views"] == 8
    a = hard["scores"]["winner"]
    assert a["mean_m"] == pytest.approx(0.075) and a["worst_m"] == 0.4
    assert a["end_difference_m"]["interval95"] == pytest.approx([-0.0125, 0.1])
    assert a["beyond_mm"]["200"] == dict(motions=1, views=1, new=1, removed=1)
    assert hard["estimates"]["scaled"]["narrow_miss"] == 2
    assert hard["estimates"]["scaled"]["joint"] == 0
    assert x["hard_blind"]["motions"] == 1


@pytest.mark.parametrize("defect", ["missing", "duplicate", "clock", "view"])
def test_reject_incomplete_pairs(defect):
    rows = cases()
    if defect == "missing":
        del rows[1]
    if defect == "duplicate":
        rows.append(rows[0])
    if defect == "clock":
        rows[0]["motion"] = "another"
    if defect == "view":
        rows[0]["appearance"] = "dust"
    with pytest.raises(ValueError):
        B.paired(rows)


def test_timing_sums_startup_and_all_intervals():
    pytest.importorskip("mujoco")
    from . import timing as T

    a = [("initial", 20000)] + [("return", 2000000)] * T.S.COUNT
    b = [("initial", 50000)] + [("update", 1000000)] * T.S.COUNT
    values = T.report([dict(targeted=a, selected=b)])
    assert values["lower"] and values["faster"] == 1
    assert values["methods"]["selected"]["total"]["median_ms"] == pytest.approx(50.05)
    with pytest.raises(ValueError):
        T.report([dict(targeted=a, selected=b[:-1])])
