"""Independent checks on camera health, phase alignment, vetoes and the locked rule."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from ..test_ledger import arrival
from . import archive, drive, ledger as L, score


def sample(part, index, arm):
    z = arrival(part, arm)
    lost = drive.outage(part, index, tuple(range(12, 20)))
    if part in L.UNGAPPED:
        return z
    status = (
        "N" if arm in ("incumbent", "forecast") else "X" if part == "stale" else "W"
    )
    z.update(
        first_gap_ms=100 * lost[0],
        receipt_ms=100 * (lost[-1] + 1),
        delivered=83 - len(lost),
        anchor_support=1,
        forecast_slots=min(9, len(lost) + 1) if arm in L.SPEED else 0,
        return_code=status,
        **{k: 0.0 for k in L.METRICS},
    )
    return z


def panels():
    return {
        part: [{arm: sample(part, i, arm) for arm in L.ARMS} for i in range(2)]
        for part in L.PARTS
    }


def test_both_receipt_parities_and_every_duration_have_frozen_counts():
    windows = [drive.outage("brief", i, tuple(range(12, 20))) for i in range(64)]
    assert {(len(k), k[0] % 2) for k in windows} == {
        (length, parity) for length in range(1, 8) for parity in (0, 1)
    }
    for i, w in enumerate(windows):
        assert L.outage("brief", i, 100 * w[0], 100 * (w[-1] + 1)) == len(w)
    with pytest.raises(ValueError):
        L.outage("stale", 0, 1200, 2000)
    with pytest.raises(ValueError):
        L.outage("braking", 0, 5600, 6400)


def test_paired_ledger_validates_expiration_and_rejects_support_that_cannot_exist():
    rows = panels()
    decoded = L.read(L.export(rows), True)
    assert decoded["stale"][0]["hybrid"]["forecast_slots"] == 9
    for part, name, key, v in (
        ("stale", "hybrid", "forecast_slots", 10),
        ("stale", "bridge", "return_code", "A"),
        ("brief", "incumbent", "supported", 81),
        ("blind", "lag", "return_code", "N"),
        ("combined", "hybrid", "shift_m", 0.04),
        ("combined", "hybrid", "anchor_support", 0),
        ("braking", "forecast", "changed_ms", 5600),
        ("combined", "learned", "before_mps", 0.1),
    ):
        copy = deepcopy(rows)
        copy[part][0][name][key] = v
        with pytest.raises(ValueError):
            L.read(L.export(copy), True)


def test_a_refusal_keeps_the_assigned_outage_but_has_no_motion_observations():
    rows = panels()
    for arm, z in rows["combined"][1].items():
        z.update(
            **{
                k: None
                for k in (
                    "return_code",
                    "anchor_support",
                    "forecast_slots",
                    *L.METRICS,
                    *L.L.DRIFT,
                )
            }
        )
        z.update(
            declined=True,
            success=False,
            reason="no_clear_option",
            hold_ms=0,
            calls=0,
            delivered=0,
        )
    data = L.read(L.export(rows), True)
    trial = data["combined"][1]["hybrid"]
    assert trial["receipt_ms"] == 2000 and not trial["success"]
    stats = L.summarize(data["combined"])
    assert (
        stats["started"] == 1
        and stats["requests"] == 2
        and stats["gap"]["hybrid"]["n"] == 1
    )


def test_new_individual_strike_and_tail_each_veto_even_with_more_arrivals():
    primary = dict(
        arms={k: dict(success=12 if k == "hybrid" else 10, strike=1) for k in L.ARMS},
        hybrid_minus=dict(
            incumbent=dict(all=dict(success=dict(interval95=[0.01, 0.2])), added=[])
        ),
        gap=dict(
            hybrid=dict(
                after_minus_native=dict(speed_mps=dict(interval95=[-0.01, -0.002])),
                metrics=dict(last_m=dict(p95=0.1), last_native_m=dict(p95=0.11)),
            )
        ),
    )
    panels = dict(combined=deepcopy(primary))
    overlap = deepcopy(primary)
    assert L.decision(primary, panels, overlap, False)["followup_simulation_only"]
    assert not L.decision(primary, panels, overlap, True)["followup_simulation_only"]
    panels["combined"]["hybrid_minus"]["incumbent"]["added"] = [0]
    overlap["gap"]["hybrid"]["metrics"]["last_m"]["p95"] = 0.12
    result = L.decision(primary, panels, overlap, False)
    assert {v["reason"] for v in result["failed"]} == {
        "new_strike",
        "worse_or_missing_p95",
    }
    assert not result["followup_simulation_only"]


def test_an_odd_frame_cannot_change_the_already_issued_second_half_of_a_plan():
    x = dict(
        estimate=np.zeros((2, 83, 3)),
        motion=np.zeros((2, 82, 3)),
        commands=np.zeros((2, 410, 2)),
    )
    x["motion"][1, 12, 0] = 0.1
    x["commands"][1, 65, 0] = 0.2
    with pytest.raises(ValueError):
        archive.clock(x, 0, 1)
    x["commands"][1, 65, 0] = 0
    x["commands"][1, 70, 0] = 0.2
    assert archive.clock(x, 0, 1) == 70


def test_receipt_cannot_improve_last_missing_estimate_or_differentiate_a_pose_jump():
    poses = np.zeros((411, 3))
    poses[:, 0] = 0.004 * np.arange(411)
    x = dict(poses=poses, commands=np.zeros((410, 2)), native=np.zeros((82, 3), "f4"))
    x["native"][:, 0] = 0.3
    x["motion"] = x["native"].copy()
    native = score.original.recover(dict(motion=x["native"]), np.zeros(3))
    x["estimate"] = native.copy()
    x["estimate"][20:, 0] -= 0.09
    values = score.gap_values(x, native, 12, 20)
    assert values["last_native_m"] == values["last_m"] == pytest.approx(0.08, abs=1e-6)
    assert values["before_mps"] == values["after_mps"] == pytest.approx(0.1, abs=1e-6)
    assert values["return_m"] == pytest.approx(0, abs=1e-6)
    assert values["return_native_m"] == pytest.approx(0.09, abs=1e-6)


def test_forecast_displacement_is_not_added_twice_at_a_nonzero_heading():
    x = drive.blank()
    x["status"][19] = ord("A")
    x["measured"][19] = [0.06, 0.0]
    native = np.zeros((83, 3))
    native[11:, 2] = np.pi / 2
    integrated = native.copy()
    integrated[20:, 1] = 0.02
    x["applied"][19] = [0.0, 0.06]
    with pytest.raises(ValueError, match="double counted"):
        score.first_return(x, "hybrid", 11, 20, native, integrated)
    x["applied"][19] = [0.0, 0.04]
    assert score.first_return(x, "hybrid", 11, 20, native, integrated) == ("A", 0.04)


def test_examples_keep_the_first_active_braking_gain_and_loss():
    rows = panels()
    rows["braking"][0]["incumbent"].update(success=False, speed_drop_mps=0.1)
    rows["braking"][1]["incumbent"]["speed_drop_mps"] = 0.05
    rows["braking"][1]["hybrid"]["success"] = False
    primary = dict(
        hybrid_minus=dict(incumbent=dict(gains=[3], losses=[], added=[], removed=[]))
    )
    examples = L.examples(primary, rows)
    assert examples == [
        dict(part="repeat", index=1, roles=["gains"]),
        dict(part="braking", index=0, roles=["gains", "slowing"]),
        dict(part="braking", index=1, roles=["losses", "slowing"]),
    ]
    rows["braking"][0]["hybrid"]["return_code"] = "H"
    assert L.examples(primary, rows) == [examples[0], examples[2]]
