"""Coverage and pilot selection remain independent from the native implementation."""

from copy import deepcopy

import pytest

from ..distant.test_observations import displacement
from . import capture, stream, study


def test_cost_includes_every_fault_and_section():
    values = {
        f"{n:02d}-{v}": {k: 1.0 for k in ("stock", "joint", *stream.METHODS)}
        for n, v, _ in study.previous.cases("dev")
    }
    for v in ("glare", "asymmetric", "veil"):
        values["22-" + v]["bridge"] = 0.7
    decision = study.choose(values)
    assert decision["qualified"] and decision["primary"] == "bridge"
    assert decision["costs"]["bridge"]["total"] == pytest.approx(0.85)
    values["08-original"]["bridge"] = 1.4
    assert not study.choose(values)["qualified"]
    del values["21-original"]
    with pytest.raises(ValueError, match="incomplete"):
        study.choose(values)


def test_invalid_angular_history_refused_even_at_matching_clock():
    rows = [dict(accepted=i > 0, transform=displacement().tolist()) for i in range(13)]
    reports = []
    last = 0
    for i in (4, 8, 12):
        item = dict(
            reason="accepted",
            omega=[0.0, 0.001, 0.0],
            attempts=[dict(start=last, reason="accepted")],
        )
        reports.append(dict(end=i, methods={"bridge": item}))
        last = i
    capture.check(rows, reports, ("bridge",))
    changed = deepcopy(reports)
    changed[1]["methods"]["bridge"]["attempts"][0]["start"] = 0
    with pytest.raises(ValueError, match="overlapping"):
        capture.check(rows, changed, ("bridge",))
    with pytest.raises(ValueError, match="opportunity"):
        capture.check(rows, reports[1:], ("bridge",))
    reports[0]["methods"]["bridge"]["omega"] = None
    with pytest.raises(ValueError, match="outcome"):
        capture.check(rows, reports, ("bridge",))
