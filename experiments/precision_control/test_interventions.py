"""Timing limits on causal changes after an optical intervention."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from . import interventions as I


def readings():
    data = dict(
        up=np.zeros(3),
        received=np.ones(83, bool),
        pixels=np.ones((83, 32), "u1"),
        commands=np.zeros((410, 2)),
        estimate=np.zeros((83, 3)),
        motion=np.zeros((82, 3)),
        peak=np.zeros((410, 11)),
    )
    for name in ("gyro", "poses", "tilt", "low", "belly", "intended"):
        data[name] = np.zeros((411, 3))
    return data


def test_initial_image_does_not_change_launch_command():
    a = readings()
    b = deepcopy(a)
    b["pixels"][0] = 2
    b["commands"][5] = 0.1
    with pytest.raises(ValueError, match="predates"):
        I.times(a, b)
    b["commands"][5] = 0
    b["commands"][10] = 0.1
    assert I.times(a, b) == (0, 200)


def test_odd_exposure_cannot_affect_a_request_until_a_plan_can_use_it():
    a = readings()
    b = deepcopy(a)
    b["received"][11] = False
    b["commands"][60] = 0.1
    assert I.times(a, b) == (1100, 1200)
    b["poses"][60] = 1
    with pytest.raises(ValueError, match="physical"):
        I.times(a, b)


def test_paired_velocity_revision_cannot_rewrite_old_inputs():
    a = readings()
    b = deepcopy(a)
    b["pixels"][10] = 3
    b["motion"][8:10] = 1
    assert I.times(a, b) == (1000, None)
    b["motion"][7] = 1
    with pytest.raises(ValueError, match="sensor"):
        I.times(a, b)


def test_no_change_without_evidence_and_no_change_during_final_coast():
    a = readings()
    b = deepcopy(a)
    assert I.times(a, b) == (None, None)
    b["commands"][10] = 1
    with pytest.raises(ValueError):
        I.times(a, b)
    with pytest.raises(ValueError):
        I.clocks(7100, 7200)


@pytest.mark.parametrize("velocity", [False, True])
def test_released_event_summary(velocity):
    folder = (I.velocity_ledger if velocity else I.ledger).HERE
    if velocity and not (folder / I.CSV).exists():
        pytest.skip("paired events not released")
    I.release(folder, folder, velocity=velocity, verify=True)
