"""Check identities, outcome accounting and independent mechanical traces."""

from dataclasses import replace
import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from trajectory_study.simulate import TICKS
from . import mission as m, archive


def test_post_and_request_pairing():
    c, s = m.conditions(744629, "combined", 0)
    start = m.Start.measure(c, s)
    assert start.plan("fixed", s.request) is None
    assert start.plan("mapped", s.request).xy == s.request.map_xy
    assert start.plan("map_region", s.request).flexible
    assert start.plan("region", s.request).xy is not None
    _, shift = m.conditions(744629, "offset", 0)
    assert start.plan("region", shift.request).xy is None
    for key, value in (
        ("run", "other"),
        ("epoch", 2),
        ("latest", 4),
        ("stop_ms", s.request.stop_ms + 1),
        ("marker", (s.request.marker + 1) % 50),
    ):
        assert start.plan("sighted", replace(s.request, **{key: value})).xy is None
    with pytest.raises(ValueError):
        start.plan("undefined", s.request)


@pytest.mark.parametrize(
    "key", ["pass", "hold", "turn", "speed", "far", "near", "strike", "xy", "decline"]
)
def test_count_every_failure_even_after_an_indication(key):
    _, s = m.conditions(744629, "combined", 0)
    gap = {
        "final": {"hi_m": 1.001 if key == "far" else 1.0},
        "minimum": {"lo_m": 0.399 if key == "near" else 0.4},
    }
    point = m.station(s)
    query = dict(
        reason="hold" if key == "decline" else "",
        xy=(point[0] + (0.051 if key == "xy" else 0.0), point[1]),
    )
    raw = dict(twist=np.zeros((11, 3)), peak=np.zeros((10, 11)))
    raw["twist"][0, :] = 0.08
    raw["twist"][1, 0] = 0.026 if key == "speed" else 0.025
    raw["twist"][-1, 2] = 0.041 if key == "turn" else 0.04
    raw["peak"][2, 3] = 1.1 if key == "strike" else 1.0
    out = m.assess(query, gap, s, raw, key == "hold")
    assert out["success"] == (key == "pass")
    assert out["incorrect"] == (key not in ("pass", "decline"))
    assert out["wrong_axis"] == (key == "xy")
    assert out["range_error"] == (key in ("near", "far"))


def test_validate_paired_trace():
    n = (1, len(m.ARMS))
    fields = dict(
        qpos=(TICKS + 1, 17),
        pose=(TICKS + 1, 3),
        rates=(TICKS + 1, 6),
        normal=(TICKS + 1, 6),
        twist=(TICKS + 1, 3),
        tilt=(TICKS + 1,),
        intended=(TICKS + 1, 3),
        belly=(TICKS + 1,),
        peak=(TICKS, 11),
        commands=(TICKS, 2),
    )
    raw = {
        k: np.zeros((*n, *dims), bool if k == "belly" else float)
        for k, dims in fields.items()
    }
    raw["qpos"][..., 3] = 1.0
    archive.check(raw, 1)
    for k, pos in (
        ("qpos", (0, 2)),
        ("pose", (25, 0)),
        ("peak", (19, 10)),
        ("commands", (TICKS - 1, 0)),
    ):
        item = raw[k].copy()
        item[(0, 0, *pos)] = 2.0
        with pytest.raises(ValueError):
            archive.check(dict(raw, **{k: item}), 1)
