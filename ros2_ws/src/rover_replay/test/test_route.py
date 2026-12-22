from dataclasses import replace
import math

import numpy as np
import pytest

from rover_replay.camera import Pose
from rover_replay.clock import Stamp
from rover_replay.geometry import Footprint
from rover_replay.ranging import coverage, simulate_scan, range_witness
from rover_replay.records import Journal, Profile, parse
from rover_replay.route_trial import run_route, independent_gap
from rover_replay.tape import Tape, export_route, play


def test_independent_gap_matches_for_points_outside():
    body = Footprint()
    rng = np.random.default_rng(341)
    for _ in range(1000):
        p = Pose(*map(float, rng.normal(size=3)))
        x, y = map(float, rng.normal(size=2))
        assert max(0.0, body.clearance(p, (x, y))) == pytest.approx(
            independent_gap(p, x, y), abs=1e-10
        )


def test_range_is_distinct_and_unknown_is_not_clear():
    scan = simulate_scan(
        Pose(0.0, 0.0, 0.0),
        ((1.3, 0.0, 0.115),),
        Stamp(1, 0),
        np.random.default_rng(14),
    )
    result = coverage(scan, Footprint(), 0.0, 0.0)
    assert 0.5 < result.forward_m < 0.6
    assert range_witness(scan, (1.3, 0.0))
    assert not range_witness(scan, (2.0, 0.0))
    assert not range_witness(scan, (0.0, 1.3))
    broken = scan.metres.copy()
    broken[90] = math.nan
    with pytest.raises(ValueError):
        coverage(replace(scan, metres=broken), Footprint(), 0.0, 0.0)


@pytest.mark.parametrize("seed,fault", [(211, "none"), (212, "jump")])
def test_integrated_success(seed, fault):
    r = run_route(seed, fault)
    s = r.summary
    assert s["verified"] and s["independent_in_band"]
    assert 0.4 <= s["final_gap_m"] <= 1.0
    assert s["hold_ms"] < s["rest_ms"] < s["verified_ms"]
    assert s["frames"] >= 3 and 0 < s["latest_target_age_max_ms"] < 120
    assert not (
        s["contact"] or s["false_green"] or s["resume_ticks"] or s["blind_ticks"]
    )
    if fault == "jump":
        assert s["rejected_fixes"] >= 1
    assert {"stage", "acquire", "approach", "settle", "arrived"} <= set(
        t["phase"] for t in r.trace
    )
    Journal.check(r.journal, Profile.read())


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("radio", "link_loss"),
        ("stop", "global_stop"),
        ("cancel", "cancel"),
        ("coverage", "unknown_space"),
        ("frozen_scan", "coverage_age"),
        ("gnss", "fix_age"),
        ("bus", "global_stop"),
        ("tf", "tf_ownership"),
        ("datum", "datum"),
        ("blocked", "clearance"),
        ("host", "invalid_sensor"),
        ("imu", "invalid_sensor"),
        ("occlusion", "target_lost"),
        ("skew", "target_lost"),
        ("wrong_id", "target_lost"),
        ("depth", "target_lost"),
        ("frozen_camera", "target_lost"),
        ("reset", "target_lost"),
        ("witness", "rest_timeout"),
    ],
)
def test_failure_never_resumes(fault, reason):
    s = run_route(211, fault).summary
    assert s["moved"] and not s["verified"] and s["reason"] == reason
    assert s["trigger_ms"] and s["hold_ms"] and s["rest_ms"]
    assert not (
        s["contact"] or s["false_green"] or s["resume_ticks"] or s["blind_ticks"]
    )
    if fault == "imu":
        assert s["outcome"] == "unconfirmed_hold"
    if fault == "host":
        assert s["hold_ms"] - s["trigger_ms"] <= 40
    if fault == "radio":
        assert s["hold_ms"] == s["trigger_ms"]


@pytest.mark.parametrize("fault", ["none", "host", "coverage", "imu", "occlusion"])
def test_replay_without_world(fault, tmp_path):
    tape = Tape()
    r = run_route(211, fault, capture=tape)
    export_route(tmp_path, r, tape)
    raw = (tmp_path / "sensors.jsonl").read_bytes()
    assert play(raw, Profile.read()) == r.journal
    assert parse((tmp_path / "summary.json").read_bytes()) == r.summary
    assert b'"final_gap_m"' not in raw and b'"obstacles"' not in raw
    assert b'"verified"' not in raw
    with pytest.raises(ValueError):
        play(raw[:-1], Profile.read())
    with pytest.raises(ValueError):
        play(raw.replace(b'"ms":20,', b'"ms":30,', 1), Profile.read())
    with pytest.raises(ValueError):
        play(raw, replace(Profile.read(), sha256="0" * 64))


def test_oblique_face_regression():
    # On these views the primary threshold saw only the grazing face.
    for seed in (71332, 71347):
        s = run_route(seed).summary
        assert s["verified"] and not s["false_green"]
