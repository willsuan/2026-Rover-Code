"""Keep physically measured motion separate from the controller's speed estimate."""

import numpy as np
import pytest

from .. import review as common
from . import review


def example():
    reports = dict(
        poses=np.zeros((411, 3)),
        commands=np.full((410, 2), 0.2),
        motion=np.zeros((82, 3), "f4"),
        native=np.zeros((82, 3), "f4"),
        forecast=np.zeros(82, bool),
    )
    reports["poses"][:, 2] = np.pi / 2
    reports["poses"][:, 1] = np.arange(411) * 0.002
    reports["commands"][120:, 0] = 0
    reports["motion"][:, 0] = 0.15
    reports["native"][:, 0] = 0.12
    reports["forecast"][12] = True
    values = dict(
        changed_ms=1400,
        shift_m=0.06,
        return_code="A",
        speed_drop_mps=-0.01,
        request_drop_mps=0.1,
    )
    return review.motion(reports, values)


def test_no_launch_velocity_or_false_heading_sign():
    row = example()
    for k in ("request", "actual", "estimate", "prior"):
        assert len(row[k]) == 83 and row[k][0] is None
    assert row["actual"][1:] == pytest.approx([0.1] * 82)
    assert row["estimate"][1:] == pytest.approx([0.15] * 82)
    assert row["prior"][1:] == pytest.approx([0.12] * 82)
    assert row["forecast"] == "0" * 13 + "1" + "0" * 69
    assert row["request"][24:26] == pytest.approx([0.2, 0.1])


def test_only_outage_reviews_include_the_speed_plot():
    for study in ("position", "velocity", "hybrid"):
        page = common.page(dict(source="</script>", study=study, cases=[]))
        assert b"__OUTAGE_VIEW__" not in page
        assert (b"function speedPlot" in page) == (study == "hybrid")
        assert b"<script src" not in page and b"https:" not in page
        assert b"\\u003c/script>" in page
