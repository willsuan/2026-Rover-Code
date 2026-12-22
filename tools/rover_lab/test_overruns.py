"""A prior overrun, an unobserved interval and a late start are distinct."""

import numpy as np

from load_replay import NS
from overruns import analyze_trace


def test_overlaps_and_gaps():
    trace = np.array(
        [[0, 0, 44 * NS, 1], [2, 50 * NS, 53 * NS, 1], [4, 98 * NS, 103 * NS, 1]],
        dtype=np.int64,
    )
    analysis = analyze_trace(trace, 20, 6)
    events = analysis["misses"]
    assert [m["slot"] for m in events] == [0, 1, 3, 4, 5]
    assert [m["cause"] for m in events] == [
        "work_exceeds_period",
        "prior_work",
        "between_jobs",
        "late_start",
        "mixed",
    ]
    assert [m["prior_overlap_ms"] for m in events] == [0, 20, 0, 0, 3]
    assert events[-1]["next_start_delay_ms"] is None
    assert events[2]["next_start_delay_ms"] == 38
    assert events[3]["late_by_ms"] == 3
    assert analysis["minimum_slack_ms"] == -24
    assert analysis["max_gap_ms"] == 50


def test_no_missing_on_boundary():
    trace = np.array([[0, 2, 20 * NS, 1], [1, 20 * NS, 20 * NS + 1, 1]], dtype=np.int64)
    analysis = analyze_trace(trace, 20, 2)
    assert analysis["misses"] == []
    assert analysis["minimum_slack_ms"] == 0
