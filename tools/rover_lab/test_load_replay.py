"""Independent validation of the load report and deadline counters."""

import numpy as np
import pytest

from load_replay import Job, NS, stats, sleep_interval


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
        assert 0 < sleep_interval(remaining, "staged") <= remaining
