"""Known gravity trajectories with clocks in both directions and interrupted vision."""

import numpy as np
import pytest

from .. import attitude
from . import clocks


def motion(offset_ms):
    stamps = np.arange(10_000_000, 35_000_000, 50_000, dtype=np.int64)
    t = (stamps - stamps[0]) * 1e-6
    q = np.stack(
        [
            attitude.exp([0.03 * np.cos(2.7 * s), 0.06 * np.sin(1.5 * s), 0.004 * s])
            for s in t
        ]
    )
    turns = np.repeat(np.eye(4)[None], len(stamps) - 1, axis=0)
    turns[:, :3, :3] = q[:-1].transpose(0, 2, 1) @ q[1:]
    turns[:, 2, 3] = 0.07
    gravity = np.array([0, 1.0, 0])
    events = [
        attitude.Reading(
            int(stamps[i] + offset_ms * 1000), "tilt", tuple(q[i].T @ gravity)
        )
        for i in range(25, len(stamps) - 25, 4)
    ]
    return clocks.Segment.build(0, stamps, turns, events)


@pytest.mark.parametrize("lag", [-225, 0, 300])
def test_recover_effective_delay(lag):
    part = motion(lag)
    scores = clocks.losses((part,))
    result = clocks.choose({"22": scores}, (22,))
    assert result["lag_ms"] == lag and result["best_deg"] < 1e-8
    assert not result["boundary"]
    for block in scores["intervals"].values():
        assert block["count"] > 80


def test_fractional_transport_and_segment_bounds():
    part = motion(0)
    vector = np.array([[0.0, 1.0, 0.0]])
    when = (part.stamps[20] + part.stamps[21]) // 2
    expected = part.rotations[20] @ attitude.exp(0.5 * part.vectors[20]) @ vector[0]
    np.testing.assert_allclose(part.transport([when], vector)[0], expected)
    with pytest.raises(ValueError, match="outside"):
        part.transport([part.stamps[0] - 1], vector)
    with pytest.raises(ValueError, match="unpaired"):
        clocks.Segment.build(0, part.stamps, part.increments, part.readings[::-1])


def test_discard_tilt_in_the_gap_and_keep_ties_at_zero():
    rows = [
        dict(
            stamp_us=i * 100_000,
            accepted=i not in (0, 5, 6),
            transform=np.eye(4).tolist(),
        )
        for i in range(10)
    ]
    tilt = [
        attitude.Reading(50_000 + i * 100_000, "tilt", (0.0, 1.0, 0.0))
        for i in range(9)
    ]
    first, second = clocks.segments(rows, tilt)
    assert (first.start, second.start) == (0, 6)
    assert first.readings == tuple(tilt[:4]) and second.readings == tuple(tilt[6:])
    assert clocks.agreement(first) == {}
    data = {"22": dict(objective=[1.0] * len(clocks.LAGS))}
    assert clocks.choose(data, (22,))["lag_ms"] == 0
    with pytest.raises(ValueError, match="sections"):
        clocks.choose(data, (12,))
