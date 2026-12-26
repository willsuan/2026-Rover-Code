"""Exposure, steering and retrospective speed comparisons have separate clocks."""

import numpy as np
import pytest

from . import returns as R


def test_only_the_first_supported_receipt_counts():
    x = dict(
        poses=np.zeros((411, 3)),
        estimate=np.zeros((83, 3)),
        supported=np.zeros(82, bool),
        commands=np.zeros((410, 2)),
    )
    # Missing 4.6 to 5.3 s. First support is a further 200 ms after return.
    x["supported"][43] = True
    x["supported"][55] = True
    x["commands"][220:230] = 0.4
    x["commands"][260:270] = 0.2
    x["poses"][220:231, 0] = np.arange(11) * 0.01
    x["poses"][260:271, 0] = np.arange(11) * 0.002
    law = dict(declined=False, original=dict(decisions=28))
    result = R.measure(list(range(46, 54)), x, law)
    assert result[:4] == [4600, 5400, 1, 200]
    assert result[-2:] == pytest.approx([0.2, 0.4])
    law["original"]["decisions"] = 27
    assert R.measure(list(range(46, 54)), x, law)[2] == 0


def test_refusal_has_no_return_evidence_but_retains_the_road_clock():
    row = R.measure(
        list(range(54, 62)), {}, dict(declined=True, original=dict(decisions=0))
    )
    assert row[:3] == [5400, 6200, 0] and not any(row[3:])
    line = ["combined", "1", "precision", *["" if k is None else str(k) for k in row]]
    record = R.decode(line, "precision", dict(calls=0, declined=True))
    assert record["end"] == 6200 and record["delay"] is None
    line[6] = "0"
    with pytest.raises(ValueError, match="refusal"):
        R.decode(line, "precision", dict(calls=0, declined=True))


@pytest.mark.parametrize("velocity", [False, True])
def test_published_return_events(velocity):
    folder = (R.V if velocity else R.L).HERE
    if velocity and not (folder / R.CSV).exists():
        pytest.skip("return events not released")
    R.release(folder, folder, velocity=velocity, verify=True)
