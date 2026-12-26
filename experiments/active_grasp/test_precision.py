"""Geometry, causality and controls for the two-view release comparison."""

from __future__ import annotations

from dataclasses import replace
import io
import numpy as np
import pytest

from grasp_revisit.policy import Inspection
from grip_depth.active import Choice, Pick, Reading
from grip_depth.placement import Landing, adjustment
from grip_search.archive import Small
from rover_replay.records import digest
from . import (
    bundles,
    calibrate,
    confirm,
    precise as P,
    precision_trial as trial,
    tail,
    tail_fit,
)


def proposal(shift=0.018, turn=0.50):
    a = Reading(1, (0.52, 0.10, 0.276), 0.31, 1.0, (80, 80))
    pos = P.shift_point(a.point, P.axis(a.angle), shift)
    q = replace(a, point=pos, pixel=(86, 79))
    pick = Pick(a, q, 1.0)
    return Inspection(
        9,
        Choice(pick, "observed"),
        Landing(True, (0.0, 0.0), 0, 1, turn),
        "observed",
        "clearance",
        0,
    )


def test_transition_requires_local_step_and_enough_evidence():
    x = np.repeat(np.arange(-0.168, -0.034, 0.004), 5)
    height = np.where(x > -0.106, 0.032, 0.0)
    assert abs(tail.transition(x, height) + 0.106) < 0.0006
    assert tail.transition(x, np.zeros_like(x)) is None
    assert tail.transition(x[:20], height[:20]) is None
    with pytest.raises(ValueError, match="profile"):
        tail.transition(x, height[:-1])


def test_uncertainty_can_veto_only():
    d = proposal(-0.015)
    retained = P.balance(d, tail.Offset(0.006, 0.002))
    assert retained is d
    veto = P.balance(d, tail.Offset(0.006, 0.004))
    assert not veto.proposed and veto.reason == "leverage"
    missing = P.balance(d, None)
    assert not missing.proposed and missing.reason == "tail_support"
    assert P.balance(missing, tail.Offset(0.0, 0.001)) == missing
    assert P.balance(proposal(), None).proposed


def test_release_sign_and_lever_invariant_after_rotation():
    d = proposal()
    p = d.choice.pick
    turn = d.landing.turn_rad
    a = P.axis(p.chosen.angle + turn)
    estimate = tail.Offset(0.008, 0.002)
    cloud = np.empty((0, 3))
    poses, obstacles = P.envelope(cloud, np.empty((0, 2)), d, estimate)
    fixed = P.corrected(d, 0.008, poses, obstacles)
    assert fixed.choice == d.choice and fixed.landing.turn_rad == turn
    assert np.allclose(fixed.landing.offset_m, -0.008 * a)
    for s, other in poses:
        # For every possible handle center, recover the same hand position.
        assert np.allclose(a * s + adjustment(other, turn), adjustment(p, turn))
    assert P.corrected(d, 0.008, poses, np.array([P.DESTINATION[:2]])) == d
    with pytest.raises(ValueError):
        P.corrected(d, float("nan"), poses, obstacles)


def test_quantile_uses_separate_calibration_and_eye_spread():
    examples = [
        dict(
            proposed=True,
            reference_m=0.006,
            eyes=dict(
                anchor=(0.0, 0.0), direct=(-0.100, -0.100), learned=(-0.101, -0.099)
            ),
        )
        for _ in range(100)
    ]
    cal = [dict(row, reference_m=0.006 + i * 0.0001) for i, row in enumerate(examples)]
    offsets, coverage = tail_fit.fit(examples, cal)
    assert coverage["learned"]["rank"] == 96
    assert np.isclose(offsets["learned"].radius_m, 0.0085)
    assert np.isclose(offsets["learned"].apply((-0.105, -0.103)).radius_m, 0.0095)
    assert np.isclose(offsets["direct"].radius_m, 0.0095)
    assert np.isclose(offsets["anchor"].center_m, 0.006)


def test_primary_and_pilot_precision_scenes_disjoint():
    seeds = []
    for pilot in (True, False):
        for k, n in trial.SIZES.items():
            seeds.extend(
                trial.fixture(k, i, pilot).seed for i in range(12 if pilot else n)
            )
    assert len(seeds) == len(set(seeds)) == 948
    assert min(seeds) > 1282021000 + 36


def test_prefix_cannot_consume_later_depth_or_rgb():
    b = bundles.load()
    cut, _ = confirm.limits(bundles.ROOT.parent / "confirmation.json")
    offsets = {
        "anchor": tail.Offset(0.004, 0.018),
        "direct": tail.Offset(0.106, 0.002),
        "learned": tail.Offset(0.106, 0.002),
    }
    spec, rgb, z = calibrate.unpack(Small(93656000, "low", "clear"))
    first = P.inspect(spec, rgb, z, b, cut, offsets)
    assert first.choices["all_sites"].frames == 5 and first.eyes
    rgb[:, 5:] ^= np.uint8(1)
    z[:, 5:] += 0.011
    data = io.BytesIO()
    np.savez(data, rgb=rgb, depth=z)
    spec["sha256"] = digest(data.getvalue())
    assert P.inspect(spec, rgb, z, b, cut, offsets) == first
    # The complete recording is still subject to its stationarity contract.
    rgb[:, 5:] = 255 - rgb[:, 5:]
    data = io.BytesIO()
    np.savez(data, rgb=rgb, depth=z)
    spec["sha256"] = digest(data.getvalue())
    with pytest.raises(ValueError, match="scene_changed"):
        P.inspect(spec, rgb, z, b, cut, offsets)
