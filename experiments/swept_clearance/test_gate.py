"""Routing controls must share options, criteria and exact physical outcomes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from corridor_study import choice, paths

from . import gate, gate_score
from .test_planner import weights
from .test_results import entry


def plan(held=False, reason="", support=0.90):
    return SimpleNamespace(held=held, reason=reason, support=support)


def option():
    return gate.Option(0.020, -0.100, 0.010, 1, 3.0, 0.15, 0.005)


def preferences():
    return SimpleNamespace(value=lambda p: p.turn)


def test_only_eligible_clearance_holds_allow_fallback():
    held = plan(True, "terminal_clearance")
    active = plan()
    safe = option()
    result = gate.choose(active, held, safe, None, preferences())
    assert set(result.values()) == {"selected"}
    for unsafe in (
        replace(safe, shaft=0.0199),
        replace(safe, sampling=0.020),
        replace(safe, tire=-0.1001),
        None,
    ):
        result = gate.choose(active, held, unsafe, None, preferences())
        assert result["any_departure"] == "selected"
        assert all(result[k] == "candidate" for k in ("fallback", "effort", "learned"))
    for a, b in [(active, plan(True, "route_unobserved")), (plan(support=0.47), held)]:
        result = gate.choose(a, b, safe, None, preferences())
        assert result["learned"] == result["fallback"] == "candidate"


def test_strict_score_and_effort_preferences():
    earlier = replace(option(), turn=0.10)
    current = replace(option(), turn=0.0, demand=3.1)
    result = gate.choose(plan(), plan(), earlier, current, preferences())
    assert result == dict(
        fallback="candidate",
        effort="selected",
        learned="candidate",
        any_departure="candidate",
    )
    earlier = replace(earlier, turn=0.101, demand=3.1)
    result = gate.choose(plan(), plan(), earlier, current, preferences())
    assert result["learned"] == "selected" and result["effort"] == "candidate"
    with pytest.raises(ValueError, match="missing"):
        gate.choose(plan(), plan(), earlier, None, preferences())


def test_fit_has_bounded_inputs_and_two_distinct_scores():
    data = [replace(option(), shaft=-0.20 if i < 30 else 0.55) for i in range(60)]
    x = np.stack([p.inputs() for p in data])
    assert x[0, 0] == -0.020 and x[-1, 0] == 0.10
    y = np.array([[i >= 30, i < 30] for i in range(len(x))], dtype=bool)
    bank = gate.fit(x, y)
    low, high = map(bank.scores, (data[0], data[-1]))
    assert low[0] < high[0] and low[1] > high[1]
    assert not bank.coefficients.flags.writeable
    with pytest.raises(ValueError, match="training"):
        gate.fit(x, np.ones_like(y))
    with pytest.raises(ValueError, match="scale"):
        gate.Weights(bank.center, bank.scale * 0, bank.coefficients)


def test_capsule_check_includes_timed_command():
    pytest.importorskip("_swept_clearance")
    route = paths.Route(3.0, 0.0, 0.0)
    cmd = choice.resolve("original", route, np.zeros(3), None)
    direct = gate.inspect(
        route, np.zeros(3), cmd, np.array([[1.45, 0.7, 1.55, 0.8, 0.14]]), weights()
    )
    assert direct.shaft > 0.2
    schedule = paths.schedule(paths.geometry(route, np.zeros((1, 3))), 0)
    poses = schedule.poses.copy()
    poses[:, 1] += 0.35
    different = replace(cmd, command=replace(schedule, poses=poses))
    checked = gate.inspect(
        route,
        np.zeros(3),
        different,
        np.array([[1.45, 0.7, 1.55, 0.8, 0.14]]),
        weights(),
    )
    assert checked.shaft < 0


def test_geometry_gain_alone_cannot_be_credited_to_learning():
    assert not set(gate_score.PRIMARY + gate_score.STRESS) & {"A", "B"}

    def outcomes(release):
        return [
            dict(entry(i, arrival=release, declined=not release), source="candidate")
            for i in range(40)
        ]

    old = outcomes(False)
    new = outcomes(True)
    cases = dict(
        selected=old,
        candidate=old,
        effort=new,
        fallback=new,
        learned=new,
        any_departure=new,
    )
    assert gate_score.verdict(gate_score.table(cases)) == dict(
        qualifies=True, learned_advantage=False
    )
    cases["fallback"] = old
    assert gate_score.verdict(gate_score.table(cases))["learned_advantage"]
    cases["learned"] = [dict(entry(0, strike=True), source="selected")] + new[1:]
    assert not gate_score.verdict(gate_score.table(cases))["qualifies"]


def test_timing_gives_each_road_one_median():
    from . import gate_timing

    rows = np.array([[[1, 10], [100, 1000], [2, 20]], [[3, 30], [4, 40], [5, 50]]])
    values = np.broadcast_to(rows[:, :, None, :], (2, 3, 4, 2))
    report = gate_timing.describe(values)
    assert report["wall"]["candidate"]["p50_ms"] == 3
    assert report["thread_cpu"]["ranking"]["p50_ms"] == 30
