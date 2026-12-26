"""Opposite processing order must leave every causal prefix and estimate unchanged."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from . import timing as T


def test_interrupted_receipt_after_inhibition_is_not_a_timed_correction():
    assert T.phase(0, 12, None) == "setup"
    assert T.phase(11, 12, None) == "adjacent"
    assert T.phase(12, 12, None) == T.phase(19, 12, None) == "missing"
    assert T.phase(20, 12, None) == "return"
    assert T.phase(21, 12, None) == "adjacent"
    assert T.phase(20, 12, 100) == T.phase(71, 12, None) == "disabled"


def test_the_same_drive_has_the_opposite_order_on_replay():
    identity = dict(
        requests=2,
        refusals=["combined/1"],
        rows=[
            dict(index=0, part="combined", producer=arm, common=12, begin=12, hold=None)
            for arm in T.ARMS
        ],
    )
    records = [
        dict(first=arm, ns={"hybrid": [1500] * 83, "incumbent": [1000] * 83})
        for arm in T.ARMS
    ]
    result = T.summary(identity, records, False)
    assert result["hybrid"]["missing_ms"]["n"] == 16
    assert result["incumbent"]["return_ms"]["n"] == 2
    assert result["paired_total_delta_ms"]["median"] == pytest.approx(0.0415)
    with pytest.raises(ValueError, match="order"):
        T.summary(identity, records, True)
    assert result == T.summary(identity, records[::-1], True)
    corrupt = deepcopy(records)
    corrupt[1]["ns"]["hybrid"][-1] = 0
    with pytest.raises(ValueError, match="duration"):
        T.summary(identity, corrupt, False)


def test_the_other_observer_matches_only_through_the_last_shared_request():
    x = T.drive.blank()
    x.update(
        motion=np.zeros((82, 3), "f4"),
        estimate=np.ones((83, 3)),
        supported=np.ones(82, bool),
    )
    steps = [
        T.sensor.Step(
            np.zeros(3),
            np.zeros(3, "f4"),
            np.zeros(3, "f4"),
            True,
            False,
            ".",
            np.zeros(2),
            np.zeros(2),
        )
        for _ in range(82)
    ]
    original = T.confirm(steps, x, 82)
    steps[18].speed[0] = 0.02
    assert T.confirm(steps, x, 18) != original
    with pytest.raises(ValueError, match="motion"):
        T.confirm(steps, x, 19)
