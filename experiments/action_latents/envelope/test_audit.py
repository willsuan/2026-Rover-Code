"""A missing choice, strike or paired improvement must fail the recount."""

from __future__ import annotations

from copy import deepcopy
import pytest
import numpy as np

from . import audit, measure
from .test_measure import synthetic


def test_independent_recount():
    data, new, old = synthetic()
    report, decisions = measure.measure(data, new, old, draws=20)
    for sensor, row in data.tape.items():

        def tally():
            return audit.recount(
                sensor,
                row,
                new[sensor],
                old,
                decisions,
                dict(actual=data.actual, hit=data.hit),
                report[sensor],
                primary=False,
            )

        assert tally() == len(report[sensor]["choices"]) * len(data.hit) * 5
        name = sensor + ".legacy.selected"
        v = decisions[name][0, 1]
        decisions[name][0, 1] = -1
        with pytest.raises(ValueError, match="choice"):
            tally()
        decisions[name][0, 1] = v
        report[sensor]["choices"]["legacy"]["offset"]["strikes"] += 1
        with pytest.raises(ValueError, match="outcome"):
            tally()


def test_bootstrap_and_decision():
    prior = np.zeros((11, 5), dtype=bool)
    after = np.ones_like(prior)
    metrics = dict(gain=11, loss=0, delta=1.0, lo=1.0, hi=1.0)
    audit.bootstrap(after, prior, metrics)
    with pytest.raises(ValueError, match="paired"):
        audit.bootstrap(prior, after, metrics)
    cases = {}
    base = dict(
        choices={
            name: dict(primary=dict(holds=3, strikes=0)) for name in ("sweep", "strip")
        },
        paired={"sweep-strip": dict(interval=dict(useful=metrics))},
    )
    for key in ("test", "lag_grip", "geometry"):
        cases[key] = dict(full=deepcopy(base))
    assert audit.verdict(cases)["pass"]
    cases["geometry"]["full"]["choices"]["sweep"]["primary"]["strikes"] = 1
    assert not audit.verdict(cases)["pass"]
    cases["test"]["full"]["paired"]["sweep-strip"]["interval"]["useful"]["lo"] = 0.1
    assert not audit.verdict(cases)["lower_bound"]
