"""Replay arithmetic and accounting tests with no fitted weights."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from . import score as s


def test_strike_before_sampling_does_not_imply_a_hold():
    z = dict(
        commands=np.zeros((10, 2)),
        peak=np.zeros((10, 11)),
        tilt=np.zeros(11),
        belly=np.zeros(11, bool),
    )
    z["peak"][5, 1] = 2.1
    stat = dict(
        declined=False,
        first_hold=None,
        hold_reason="",
        impact=dict(first_ms=102, peak_n=2.1),
    )
    assert not s.validate_drive(stat, z)
    stat["impact"]["first_ms"] = 120
    with pytest.raises(ValueError, match="solver force"):
        s.validate_drive(stat, z)
    stat["impact"]["first_ms"] = 102
    z["belly"][6] = True
    z["peak"][5, 10] = 1.1
    with pytest.raises(ValueError, match="incorrect hold"):
        s.validate_drive(stat, z)
    stat.update(first_hold=6, hold_reason="contact")
    assert s.validate_drive(stat, z)
    z["commands"][6, 1] = 0.1
    with pytest.raises(ValueError, match="incorrect hold"):
        s.validate_drive(stat, z)


def test_differences_preserve_whole_course_pairing():
    def rows(values):
        return [dict(success=bool(v), strike=False, incorrect=False) for v in values]

    report = s.differences(rows([1, 0, 1, 1, 1]), rows([0, 1, 1, 0, 1]))
    assert report["gained"] == 2 and report["lost"] == 1 and report["drives"] == 5
    assert report["samples"] == 4000


def test_held_request_does_not_pollute_observer_miss_counts():
    d = {x: False for x in s.FLAGS}
    d.update(
        held=True, declined=True, hold_reason="missing", reason="hold", error_m=None
    )
    report = s.summarize([d])
    assert report["holds"] == {"missing": 1} and report["refusals"] == {}
    assert report["axis_m"] is None and report["n"] == 1


def test_axial_timing_must_match_the_proposal():
    c, scene = s.mission.conditions(744629, "test", 0)
    cfg = s.archive.Settings()
    curve = s.paths.geometry(c.route, np.zeros((1, 3)))
    result = dict(
        summary=dict(
            declined=False,
            knots_m=[0.0, 0.0, 0.0],
            eligible=1,
            candidates=1,
            coverage=1.0,
            clearance_m=0.2,
            demand_m=float(curve.demand[0]),
        ),
        terminal=None,
    )
    path = c.route.sample(np.arange(s.TICKS + 1) / s.BLOCK)[0]

    class Fixed:
        def plan(self, *args):
            return None

    args = c, scene, Fixed(), "fixed", result, dict(intended=path), cfg
    assert s.validate_route(*args) == (False, False)
    path[8, 1] += 0.01
    with pytest.raises(ValueError, match="trajectory"):
        s.validate_route(*args)
