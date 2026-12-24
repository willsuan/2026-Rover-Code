import numpy as np
import pytest

from rover_replay.records import digest
from trajectory_study.simulate import TICKS

from . import failures as F


def test_contact_cases():
    raw = F.FIXTURE.read_bytes()
    assert (
        digest(raw)
        == "58168f531da603737e497a9a08c80576e229f7c18c76fcf4ae492bbb7b4bd80f"
    )
    results = {(i, k): r for i, k, r in F.review(raw)}
    assert results[87, "mixed"]["geometry"] == "arm_wheel_rear_left"
    assert results[87, "average"]["geometry"] == "arm_wheel_middle_left"
    assert not results[179, "average"]["peak_n"]
    assert results[179, "mixed"]["first_ms"] == 4904
    assert results[179, "mixed"]["observed_ms"] == 4920
    hidden = results[417, "mixed"]
    assert hidden["first_ms"] == 4182
    assert hidden["observed_ms"] is None
    assert hidden["fine_ticks"] == 3 and hidden["sampled_ticks"] == 0
    assert all(results[417, k]["peak_n"] > 140.0 for k in F.METHODS)
    assert not F.compare(hidden, dict(hidden, geometry="other"))
    assert not F.compare(hidden, dict(hidden, peak_n=hidden["peak_n"] + 1))


def test_early_hold_during_interval():
    u = np.zeros((TICKS, 2))
    u[:7, 0] = 0.25
    assert F.pack(u) == [[7, 0.25, 0.0], [TICKS, 0.0, 0.0]]
    assert np.array_equal(u, F.unpack(F.pack(u)))


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[TICKS - 1, 0.0, 0.0]],
        [[TICKS + 1, 0.0, 0.0]],
        [[0, 0.0, 0.0]],
        [[True, 0.25, 0.25], [TICKS, 0.0, 0.0]],
        [[TICKS, 0.0, np.nan]],
        [[TICKS, 0.0, 20.0]],
        [[3, 0.0, 0.0], [TICKS, 0.0, 0.0]],
    ],
)
def test_reject_invalid_evidence(rows):
    with pytest.raises(ValueError):
        F.unpack(rows)
