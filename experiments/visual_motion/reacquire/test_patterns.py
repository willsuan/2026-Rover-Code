"""Paired optical intervention, with the original failures as explicit regressions."""

import numpy as np
import pytest
from . import cache, compete, data, patterns, wide


def test_shared_motion_and_original_pixels():
    seed = patterns.PILOT
    i = 2
    views = patterns.acquire(seed, i)
    case, start, end = patterns.draw(seed, i)
    assert end - start == 9 and tuple(views) == patterns.VIEWS
    for name, style in (("gravel", "compound"), ("bands", "bands")):
        expected = data.acquire(patterns.S.draw(seed, style, i), start, end)
        assert all(np.array_equal(views[name][k], v) for k, v in expected.items())
    assert len({x["images"].tobytes() for x in views.values()}) == len(views)
    for k in ("truth", "gyro", "commands", "up", "index"):
        assert all(np.array_equal(x[k], views["gravel"][k]) for x in views.values())


@pytest.mark.parametrize(
    "part,index,veto",
    [
        ("bands", 86, True),
        ("bands", 147, True),
        ("bands", 367, False),
        ("dev", 218, False),
    ],
)
def test_preserve_supported_local_peak(part, index, veto):
    x = data.acquire(*data.draw(data.SEED, part, index))
    e = cache.observations(x)
    w = wide.confirm(e, wide.proposal(e))
    assert w.delta is not None
    before = e.pixels.copy()
    c = compete.decide(e)
    assert (c.reason == "local_support") == veto
    assert (c.delta is None) == veto
    if not veto:
        assert np.array_equal(c.delta, w.delta)
    assert np.array_equal(before, e.pixels)
