"""Causal support, time alignment, physical replay and mechanism checks."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from study_io import opencv
from trajectory_study.trials import fingerprint
from .. import simulate
from . import archive, correction as V, drive, ledger, score


def edge():
    # Anchor zero, delivery, valid and strong coarse, refined and trusted.
    return np.array([0, 1, 1, 1, 1, 1, 0.2, 0.4, 0.01, 0.02, 0.03, -0.01])


def test_nonlocal_mass_stays_on_the_prior():
    sample = edge()
    status, delta = V.choose("weighted", 2, sample)
    assert status == "A"
    np.testing.assert_allclose(delta, [0.014, 0], atol=1e-16)
    np.testing.assert_equal(V.choose("direct", 2, sample)[1], sample[10:])
    sample[5] = 0
    np.testing.assert_allclose(V.choose("weighted", 2, sample)[1], [0.002, 0.004])
    np.testing.assert_equal(V.choose("direct", 2, sample)[1], sample[8:10])
    sample[3] = 0
    for method in V.METHODS:
        assert V.choose(method, 2, sample)[0] == "W"


def test_no_bridge_for_velocity_even_when_pose_can_reacquire():
    sample = edge()
    for method in V.METHODS:
        status, delta = V.choose(method, 10, sample)
        assert status == "S" and not delta.any()
        missing = np.zeros(V.WIDTH)
        missing[0] = -1
        assert V.choose(method, 12, missing)[0] == "M"
        missing[1] = 1
        assert V.choose(method, 12, missing)[0] == "N"
        missing[0] = 10
        assert V.choose(method, 12, missing)[0] == "I"


@pytest.mark.parametrize(
    "key,value",
    [(0, 2), (0, 1), (0, -1), (1, 0), (2, 0), (4, 0), (6, 0.9), (7, -1), (9, np.nan)],
)
def test_inconsistent_edge_rejected(key, value):
    x = edge()
    x[key] = value
    with pytest.raises(ValueError):
        V.choose("weighted", 2, x)


def test_correction_conserves_displacement_under_turns_without_changing_the_gyro():
    x = edge()
    x[10:] = [0.4, 0.3]
    status, delta = V.choose("direct", 2, x)
    assert status == "C"
    np.testing.assert_allclose(delta, [0.048, 0.036])
    v = np.array([[0.1, 0.2, 0.9], [0.35, -0.07, -0.6]], "f4")
    yaw = np.r_[0, v[:, 2].astype(float).cumsum() * 0.1] + 1.5
    before = v.copy()
    candidate = V.distribute(v, yaw, delta)
    np.testing.assert_array_equal(v, before)
    np.testing.assert_array_equal(v[:, 2], candidate[:, 2])
    for j in range(2):
        t = np.mean(yaw[j : j + 2])
        world = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        moved = world @ (candidate[j, :2].astype(float) - v[j, :2])
        np.testing.assert_allclose(0.1 * moved, delta / 2, atol=1e-8, rtol=0)
    with pytest.raises(ValueError, match="interval"):
        V.distribute(v, yaw[::-1], delta)


def test_old_corrections_age_out_and_cannot_restart_after_a_hold():
    history = V.recency("A" + "M" * 9 + "S" + "H" * 24)
    assert (
        history[0] == -1 and history[1] == 0 and history[10] == 18 and history[11] == -1
    )
    assert np.all(history[12:] == -1)
    with pytest.raises(ValueError):
        V.recency("AH" + "A" * 33)
    assert np.all(V.recency("D" * 35) == -1)


def test_truth_only_speed_error_keeps_fallback_intervals():
    poses = np.zeros((11, 3))
    poses[:, 2] = np.pi / 2
    poses[5, 1] = 0.03
    poses[10, 1] = 0.07
    z = dict(
        poses=poses,
        prior=np.array([[0.1, 0.0, 0.0], [0.3, 0.0, 0.0]]),
        motion=np.array([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]),
    )
    assert score.longitudinal(z, 2) == pytest.approx((0.15, 0.05))
    assert score.longitudinal(z, 0) == (None, None)
    rows = [
        dict(
            weighted=dict(
                status="AM" + "H" * 33, before_mps=0.15, after_mps=0.05, calls=3
            )
        ),
        dict(weighted=dict(status="M" * 35, before_mps=0.20, after_mps=0.20, calls=36)),
        dict(weighted=dict(status="D" * 35, before_mps=None, after_mps=None, calls=0)),
    ]
    summary = ledger.mechanism(rows, "weighted")
    assert summary["intervals"] == 74 and summary["excluded"] == 1
    assert summary["after_minus_before_mps"]["mean"] == pytest.approx(-0.05)
    assert summary["age_in_history_ms"] == {"0": 1, "200": 1, "none": 35}


def test_independent_draw_layout_and_counts():
    assert ledger.PARTS == drive.PARTS and sum(ledger.PARTS.values()) == 752
    assert ledger.ARMS == drive.ARMS and ledger.STATUS == V.STATUS
    assert ledger.PARTS["combined"] + ledger.PARTS["repeat"] == 384


def test_blind_physics_matches_uncorrected_reader_without_refitting():
    for module in ("_ground_alignment", "_stereo_preview", "_corridor_sweep"):
        pytest.importorskip(module)
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = simulate.S.setup(True)
    config = archive.recipe("blind", bank, True)
    case = simulate.scenario(config["seed"], "blind", 0, bank)
    base = drive.drive(*case, "blind", "precision")
    assert not base.run.proposal.held
    for arm in V.METHODS:
        corrected = drive.drive(*case, "blind", arm)
        assert corrected.evidence["status"].tobytes() == b"M" * 35
        assert fingerprint(corrected.run.physical) == fingerprint(base.run.physical)
        assert corrected.run.summary() == base.run.summary()
        for field in ("motion", "estimate", "offers", "predictions"):
            np.testing.assert_array_equal(
                corrected.evidence[field], base.evidence[field]
            )


@pytest.mark.skipif(
    not (ledger.HERE / ledger.L.CSV).exists(), reason="measurements not released"
)
def test_velocity_release():
    ledger.verify(ledger.HERE)


def test_trajectory_rejects_hidden_motion_after_first_pair():
    x = drive.blank()
    x.update(
        motion=np.zeros_like(x["prior"]),
        received=np.ones(83, bool),
        estimate=np.zeros((83, 3)),
        poses=np.zeros((411, 3)),
    )
    x["received"][1::2] = False
    x["status"][:] = np.frombuffer(b"A" + b"H" * 34, "u1")
    x["age"][1] = 0
    x["edge"][0] = edge()
    x["delta"][0] = np.array([0.014, 0])
    x["motion"][:2, 0] = 0.07
    counts = dict(calls=2, declined=False)
    assert score.history("weighted", x, counts)["after_mps"] == pytest.approx(0.07)
    x["motion"][2, 0] = 0.1
    with pytest.raises(ValueError, match="late"):
        score.history("weighted", x, counts)


def test_ledger_enforces_missing_camera_clock_and_fixed_lags():
    assert ledger.delivery("combined", "A" * 5 + "MMMM" + "S" + "A" * 25)
    assert not ledger.delivery("combined", "A" * 5 + "MMM" + "S" + "A" * 26)
    assert not ledger.delivery("combined", "A" * 35)
    assert not ledger.delivery("restored", "AAAS")
    assert not ledger.delivery("blind", "MA")
    assert ledger.delivery("ordinary", "AIWWCC")
    assert ledger.delivery("combined", "WW")


def test_velocity_gate_requires_both_speed_and_arrivals():
    def entry(index, chosen):
        return {
            "arms": {
                name: dict(success=32 if name == chosen else 30, strike=index)
                for name in ledger.ARMS
            },
            "weighted_minus": {
                "precision": {"all": {"success": dict(interval95=[0.001, 0.02])}}
            },
            "velocity": {
                "weighted": {"after_minus_before_mps": dict(interval95=[-0.01, -0.001])}
            },
        }

    combined = entry(0, "weighted")
    results = {"ordinary": entry(0, "weighted")}
    assert ledger.decision(combined, results, False)["followup_simulation_only"]
    assert not ledger.decision(combined, results, True)["followup_simulation_only"]
    results["ordinary"]["arms"]["incumbent"]["success"] = 33
    assert not ledger.decision(combined, results, False)["followup_simulation_only"]
    combined["velocity"]["weighted"]["after_minus_before_mps"]["interval95"][1] = 0.0
    gate = ledger.decision(combined, {}, False)
    assert gate["failed"][0]["reason"] == "velocity_upper_bound"
