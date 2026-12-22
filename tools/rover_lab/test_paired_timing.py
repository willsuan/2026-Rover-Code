import numpy as np
from paired_timing import compare_intervals, load


def events(*at):
    return np.array(
        [(i, t * load.NS, t * load.NS, 1) for i, t in enumerate(at)], np.int64
    )


def test_deadline_blocks_use_wall_time_including_exact_boundary():
    t = events(0, 20, 60, 10000, 10020, 10040)
    r = events(0, 15, 25, 45, 9999, 10050)
    assert compare_intervals(t, r, 12) == dict(
        blocks=2,
        reference=2,
        candidate=2,
        reference_only=0,
        candidate_only=0,
        both=2,
        neither=0,
    )
    assert compare_intervals(t, events(0, 10, 20, 30, 40), 12)["reference_only"] == 2
