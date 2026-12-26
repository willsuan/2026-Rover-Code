from pathlib import Path

import numpy as np
import pytest

from . import recount


def test_independent_selection_and_terminal_rules():
    z = np.zeros((3, 7, 4, 5))
    z[0, 3, -1, 0] = 1.2
    z[0, 3, -1, 2] = 2 * np.pi
    z[1, 6, -1, 0] = 1.2
    cost, arrival = recount.pose_cost(z)
    allowed = np.zeros((3, 7), bool)
    allowed[0] = True
    allowed[2, [2, 4]] = True
    contact = np.zeros_like(allowed)
    contact[:, 6] = True
    pick = recount.choice(allowed, cost)
    np.testing.assert_array_equal(pick[:, 0], [3, -1, 2])
    summary = recount.flags(pick, contact, cost, arrival)
    np.testing.assert_array_equal(summary["terminal"][:, 0], [True, False, False])
    np.testing.assert_array_equal(summary["useful"][:, 0], [True, False, True])
    assert not summary["strikes"].any()
    pick[1, 0] = -2
    with pytest.raises(ValueError):
        recount.flags(pick, contact, cost, arrival)


def test_alternatives_within_a_start_are_not_independent_calibration_cases():
    score = np.ones((99, 7)) * 0.6
    score[0, :3] = 0.1
    allowed = np.ones_like(score, bool)
    hit = np.ones_like(allowed)
    cutoff = recount.threshold(score, allowed, hit, 1)
    assert cutoff == dict(positive_groups=99, rank=1, percent=1, value=0.1)
    assert recount.threshold(score, allowed, hit, 5)["value"] == 0.6
    allowed[0] = False
    assert recount.threshold(score, allowed, hit, 1)["value"] == 0.6
    hit[0] = False
    assert recount.threshold(score, allowed, hit, 1)["value"] == 0


def test_strict_cutoff_applies_even_at_ties():
    rows = dict(link=np.full((3, 7), 0.2), support=np.ones((3, 7), bool))
    rows["m.probability"] = np.full((3, 7), 0.3)
    rows["support"][0] = False
    rows["m.probability"][1] = 0.25
    rows["link"][2] = 0.21
    levels = {"1": {"value": 0.3}, "5": {"value": 0.5}}
    geo = {"1": {"value": 0.105}, "5": {"value": 0.2}}
    masks = dict(
        recount.masks(rows, "m", dict(geometry=geo, models={"m": dict(levels=levels)}))
    )
    assert not masks["guarded1"][0].any() and masks["guarded1"][1].all()
    assert not masks["height1"][2].any() and not masks["screen1"][2].any()
    assert masks["guarded5"][2].all()
    with pytest.raises(ValueError, match="changed"):
        recount.compare(masks, "screen1", masks["screen1"].astype("i1"))


def test_panel_hashes_and_assignments_are_pinned(tmp_path: Path):
    f = tmp_path / "record"
    f.write_bytes(b"x")
    with pytest.raises(ValueError):
        recount.body(f, "0" * 64)
    assert recount.dimensions("lag_grip_no_wheels") == ("lag_grip", "no_wheels", None)
    assert recount.dimensions("wrong_view") == ("test", "wrong_view", "fp32")
    assert recount.dimensions("geometry_bf16") == ("geometry", "clean", "bf16")
    with pytest.raises(ValueError):
        recount.dimensions("gyro_bias_bf16")
