"""Independent validation of the load report and deadline counters."""

import numpy as np
import pytest

from check_load import origins
from load_replay import JOBS, Job, NS, stats, sleep_interval


def test_count_skipped_slots_separately_from_late_results():
    t = np.array(
        [[0, 2 * NS, 10 * NS, 1], [1, 20 * NS, 41 * NS, 0], [3, 61 * NS, 62 * NS, 1]],
        dtype=np.int64,
    )
    s = stats(Job("mock", 20), 1, t)
    assert (s["scheduled"], s["completed"], s["skipped"], s["late"]) == (50, 3, 47, 1)
    assert s["result_sum"] == 2
    assert s["response_ms"]["100"] == 21.0
    assert s["work_ms"]["100"] == 21.0
    assert s["dispatch_ms"]["100"] == 2.0


@pytest.mark.parametrize(
    "bad", [(1, 0, 0), (1, 1, 2), (0, 2, -1), (1, 3, -1), (0, 2, 24 * NS)]
)
def test_reject_incoherent_trace(bad):
    t = np.array([[0, 2 * NS, 5 * NS, 0], [1, 20 * NS, 21 * NS, 1]], dtype=np.int64)
    i, j, value = bad
    t[i, j] = value
    with pytest.raises(ValueError):
        stats(Job("mock", 20), 1, t)


def test_staged_wait_is_bounded():
    for remaining in np.geomspace(1.0e-7, 2.0, 80):
        assert sleep_interval(remaining, "direct") == remaining
        for mode in ("staged", "control", "paced"):
            assert 0 < sleep_interval(remaining, mode) <= remaining


def test_schedule_phase_and_legacy_alignment():
    assert set(origins({}, JOBS).values()) == {0}
    expected = {"lease": 0, "post": 3, "record": 7, "plan": 17, "grip": 5}
    assert origins({"schedule": "spread", "phase_ms": expected}, JOBS) == expected
    for invalid in (
        dict(schedule="spread"),
        dict(phase_ms=expected),
        dict(schedule="aligned", phase_ms=expected),
        dict(schedule="x", phase_ms=expected),
        dict(schedule="spread", phase_ms=dict(expected, lease=False)),
    ):
        with pytest.raises(ValueError):
            origins(invalid, JOBS)
