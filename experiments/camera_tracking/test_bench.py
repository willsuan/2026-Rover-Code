"""The timed path must solve the exact same search with the same measured history."""

from collections import Counter, defaultdict
from dataclasses import replace
import numpy as np
import pytest
from trajectory_study import route
from . import bench as B


def test_matched_order():
    rows = [B.order(i) for i in range(10)]
    ideal = Counter({k: 2 for k in B.ARMS})
    assert all(set(x) == set(B.ARMS) for x in rows)
    assert all(Counter(col) == ideal for col in zip(*rows))
    counts = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
    assert len(counts) == 20 and set(counts.values()) == {2}


def make_case(n):
    ref = route.Route(2.7, -0.22, 0.125)
    pose = ref.sample(n)[0] + np.array([-0.02, 0.018, 0.03])
    rng = np.random.default_rng(2006)
    return B.Case(
        ref.target(n, pose),
        rng.uniform(-0.4, 0.7, (n, 2)),
        rng.normal(0, 0.2, (n, 3)),
        np.zeros((20, 2), "f4") if n else None,
    )


@pytest.mark.parametrize("step", (0, 6, 20, 36, 70))
@pytest.mark.parametrize("method", ("fixed", "identified"))
def test_roundtrip(step, method):
    x = make_case(step)
    times = defaultdict(list)
    response = B.measure(method, None, x, times)
    assert response.candidates == 48 and response.predicted.shape == (20, 3)
    report = B.latency(times)
    assert report["plans_21"]["n"] == report["plans_3"]["n"] == 2
    assert report["decision"]["n"] == report["condition"]["n"] == 1
    assert report["all_predictions"]["n"] == 1
    h = x.query().history
    if step < 20:
        assert (
            not h.actions[0, : 20 - step].any() and not h.motion[0, : 20 - step].any()
        )
    if step:
        valid = min(step, 20)
        assert np.array_equal(h.actions[0, -valid:], x.commands[-valid:].astype("f4"))


def test_rejects_invalid_plan():
    c = make_case(6)
    for name, case in (
        ("fixed", replace(c, previous=None)),
        ("dynamic", c),
        ("invalid", c),
    ):
        with pytest.raises(ValueError):
            B.measure(name, None, case, defaultdict(list))
    with pytest.raises(ValueError):
        B.Clock(None).report(defaultdict(list))
    with pytest.raises(ValueError):
        B.latency({"decision": [0]})
