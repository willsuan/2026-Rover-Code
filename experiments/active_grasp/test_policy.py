"""Regressions on disclosed development captures, without touching test seeds."""

from __future__ import annotations

from copy import deepcopy
import io

import numpy as np
import pytest

from grip_search.archive import Small
from grasp_revisit import trial as T
from rover_replay.records import digest
from . import archive, bundles, calibrate, policy


@pytest.fixture(scope="module")
def weights():
    return bundles.load()


def decisions(item, b):
    spec, rgb, z = calibrate.unpack(item)
    decision = policy.inspect(spec, rgb, z, b.readers, b.model, b.limits)
    archive.reference(spec, rgb, z, b, decision)
    return decision


def test_jump_on_static_tool(weights):
    case = Small(93656003, "low", "holes")
    result = decisions(case, weights)
    assert result.stage == "unstable"
    assert not result.decisions["baseline"].proposed
    restored = result.decisions["guarded"]
    assert restored.proposed and restored.frames == 9
    assert policy.B.shift(restored.choice.pick) >= 0
    assert restored.prior_cluster < 4


def test_smoothing_cannot_rescue_a_blocked_sweep(weights):
    case = Small(93658213, "low", "holes")
    result = decisions(case, weights)
    assert result.stage == "clearance"
    assert result.decisions["learned"].proposed
    assert not result.decisions["guarded"].proposed
    # This exact learned-only ablation produced a pad impact in development.


def test_thin_obstruction_stays_held(weights):
    case = T.Scene(93660003, "thin", "holes")
    result = decisions(case, weights)
    assert not any(d.proposed for d in result.decisions.values())


def test_guarded_never_uses_adjusted_clearance(weights, monkeypatch):
    b = weights

    def forbidden(*a):
        pytest.fail("denoised point cloud in guarded sweep")

    monkeypatch.setattr(policy, "corrected", forbidden)
    spec, rgb, z = calibrate.unpack(Small(93658213, "low", "holes"))
    result = policy.inspect(spec, rgb, z, b.readers, b.model, b.limits, only="guarded")
    assert not result.decisions["guarded"].proposed


def test_prefix_independent_of_later_measurements(weights):
    b = weights
    spec, rgb, z = calibrate.unpack(Small(93656000, "low", "clear"))
    first = policy.inspect(spec, rgb, z, b.readers, b.model, b.limits)
    assert first.stage == "prefix" and not first.agreement
    z[:, 5:] += 0.019
    data = io.BytesIO()
    np.savez(data, rgb=rgb, depth=z)
    spec["sha256"] = digest(data.getvalue())
    assert policy.inspect(spec, rgb, z, b.readers, b.model, b.limits) == first


def test_bad_capture_does_not_trigger_fallback(weights):
    b = weights
    spec, rgb, z = calibrate.unpack(Small(93656003, "low", "holes"))
    spec["frames"][1][6]["settled"] = False
    with pytest.raises(ValueError, match="rig_changed"):
        policy.inspect(spec, rgb, z, b.readers, b.model, b.limits)


def test_wrong_object_cannot_be_counted_as_release(weights):
    row, arrays = archive.run("negative", 0, weights, pilot=True)
    assert not arrays["events"].any()
    fake = deepcopy(row)
    fake["outcomes"]["guarded"]["verified"] = True
    with pytest.raises(ValueError, match="inconsistent"):
        archive.vector(fake, weights.limits)


def test_trial_identifiers_disjoint():
    seeds = []
    for pilot in (False, True):
        for group in archive.SIZES:
            seeds.extend(
                archive.fixture(group, i, pilot).seed
                for i in range(archive.count(group, pilot))
            )
    assert len(seeds) == len(set(seeds))
    assert min(seeds) > calibrate.START + calibrate.COUNT


def test_fault_after_prefix_holds_recovered_grasp(weights):
    from .sensors import perturb

    b = weights
    item = Small(93656003, "low", "holes")
    spec, rgb, z = calibrate.unpack(item)
    altered = perturb(item, z, 3.0)
    assert np.array_equal(altered[:, :5], z[:, :5], equal_nan=True)
    data = io.BytesIO()
    np.savez(data, rgb=rgb, depth=altered)
    spec["sha256"] = digest(data.getvalue())
    result = policy.inspect(
        spec, rgb, altered, b.readers, b.model, b.limits, only="guarded"
    )
    assert result.decisions["guarded"].reason == "motion"
    assert not result.decisions["guarded"].proposed
