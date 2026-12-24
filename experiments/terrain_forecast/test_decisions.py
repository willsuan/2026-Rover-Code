from dataclasses import replace

import numpy as np
import pytest

from .decisions import (
    CENTER,
    GOALS,
    choose,
    cost,
    decisions,
    forecast,
    ranking,
    realized,
    compare,
)
from .evaluate import assess
from .test_dataset import fixture


def test_straight_cost_and_exact_ties():
    pose = np.broadcast_to(GOALS[0], (2, 7, 3)).copy()
    pose[0, 1, 0] += 0.125
    pose[1, 3, 2] += 2 * np.pi - 0.25
    c = cost(pose)
    assert c.shape == (2, 5, 7)
    assert c[0, 0, 1] == pytest.approx(0.125)
    assert c[1, 0, 3] == pytest.approx(0.1)
    assert choose(c)[0, 0] == CENTER
    assert choose(c)[1, 0] == CENTER - 1
    assert choose(c)[0, 1] == CENTER
    # A real advantage, however small, should not be rounded away.
    c[0, 0, :] = 1.0
    c[0, 0, 6] = np.nextafter(1.0, 0.0)
    assert choose(c)[0, 0] == 6
    with pytest.raises(ValueError):
        choose(c[:, :, :6])
    with pytest.raises(ValueError):
        cost(pose[:, :6])
    pose[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        cost(pose)


def test_score_unexecuted_alternatives_and_retain_contact():
    # The predicted plan chooses index 1 for every goal. Only its own
    # simulated outcome counts. The minimum true cost and contact may differ.
    truth = np.ones((2, 3, 5, 7))
    truth[:, :, :, 5] = 0.2
    truth[0, :, :, 1] = 0.219
    truth[1, :, :, 1] = 0.24
    index = np.ones(truth.shape[:-1], dtype=int)
    hit = np.zeros((2, 3, 7), bool)
    hit[1, 2, 1] = True
    hit[0, 0, 5] = True
    a = realized(index, truth, hit)
    assert a["contact"].sum() == 5
    assert a["within_2cm"].sum() == 15
    assert not a["optimal"].any()
    s = decisions(a)
    assert s["straight"]["counts"]["contact"] == 1
    assert s["offset"]["counts"]["contact"] == 4
    assert s["straight"]["regret_m"]["mean"] == pytest.approx(0.0295)
    index[0, 0, 0] = -1
    with pytest.raises(ValueError):
        realized(index, truth, hit)


def test_branch_effect_is_difference_of_differences():
    d = fixture(3)
    p = d.path.astype(float)
    p[:, -1, 0] += 0.1
    p[1::3, -1, 0] += 0.25
    p[2::3, -1, 2] += 2 * np.pi + 0.2
    stats, group = forecast(p, d)
    np.testing.assert_allclose(group["position_m"], (0.1 + 0.35 + 0.1) / 3)
    np.testing.assert_allclose(group["effect_m"], 0.125)
    np.testing.assert_allclose(group["effect_rad"], 0.1)
    assert stats["change"]["effect_m"]["n"] == 6
    np.testing.assert_allclose(group["average_m"], group["position_m"] / 20)
    assert stats["level"]["position_m"]["mean"] == pytest.approx(0.1)


def test_selection_depends_only_on_predictions():
    d = fixture(7)
    # Interpret 21 outcomes as 3 branches with 7 plans each.
    d = replace(d, plans=7, groups=1)
    paths = {"example": d.path.copy()}
    score, _, indices = ranking(d, paths)
    assert score["example"]["straight"]["rates"]["optimal"] == 1
    assert score["example"]["offset"]["regret_m"]["maximum"] == 0
    assert (indices["center"] == CENTER).all()
    other = replace(d, path=np.roll(d.path, 2, axis=0))
    s2, _, picks = ranking(other, paths)
    np.testing.assert_array_equal(picks["example"], indices["example"])
    assert s2["example"]["offset"]["regret_m"]["maximum"] > 0
    with pytest.raises(ValueError):
        ranking(fixture(7), paths)


def test_resampling_unit_is_the_entire_group():
    d = fixture(4)
    summary = {}
    for name in ("motion", "ridge", "height", "ordinary", "blind", "paired"):
        adjusted = d.path.copy()
        adjusted[:, -1, 0] += np.repeat([0.1, 0.1, 0.25, 0.25], 3)
        _, per_drive = forecast(d.path if name == "paired" else adjusted, d)
        summary[name] = per_drive
    p = compare(summary)
    assert p["drives"] == 4
    v = p["candidate_minus_reference"]["paired_vs_height"]["position_m"]
    assert v["mean"] == pytest.approx(-0.175)
    assert v["interval95"] == pytest.approx([-0.25, -0.1])
    assert p == compare(summary)


def test_unequal_motion_inputs_across_branches_are_rejected():
    d = fixture(3)
    d.x.baseline[1, 9, 0] += 0.5
    with pytest.raises(ValueError, match="siblings"):
        assess(d, {}, {})
