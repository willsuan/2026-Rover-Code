import numpy as np
import pytest

from writer_budget import NS, window


def series(*times):
    return np.array(
        [(i, round(a * NS), round(b * NS), 1) for i, (a, b) in enumerate(times)],
        np.int64,
    )


def test_source_age_includes_processing_and_link_delay():
    raw = series((0.1, 0.6), (20.2, 20.6), (57.0, 58.0))
    assert window(raw)["first_rejected_slot"] is None
    assert window(raw, 2000)["first_rejected_slot"] == 2
    assert window(raw, 2000)["gaps_ge_40_ms"] == 0
    assert window(raw, 2000)["quantized_ge_40_ms"] == 1
    assert window(raw, 2200)["gaps_ge_40_ms"] == 1


def test_first_expiry_latches_and_gaps_are_not_resumes():
    r = window(series((0, 1), (35, 40), (58, 59), (114, 115)))
    assert r["gaps_ge_40_ms"] == 2
    assert r["admitted_before_inhibit"] == 1
    assert r["first_rejected_slot"] == 1
    assert window(series((0, 40), (45, 46)))["first_rejected_slot"] == 0
    assert window(series((20, 20.3), (20.7, 21.0)))["duplicate_issue_ms"] == 1


def test_reject_bad_period_records():
    for raw in (
        series((5, 6)),
        series((2, 1), (3, 4)),
        series((1, 4), (3, 7)),
        series((0, 1), (2, 3)).astype(float),
    ):
        with pytest.raises(ValueError):
            window(raw)
