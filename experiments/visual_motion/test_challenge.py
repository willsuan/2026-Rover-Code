"""The stripe diagnostic must be reproducible without fitting the gate."""

import numpy as np
import pytest
from rover_replay.records import parse
from . import challenge as C


def test_radius_boundary():
    assert C.pick(np.array([0.08, 0.080001, 0.2]), np.array([0.01, 0.08, 0.081])) == [1]


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1.0])
def test_invalid_radius(bad):
    with pytest.raises(ValueError):
        C.pick(np.ones(3), np.array([0.08, 0.06, bad]))


def test_selected():
    d = parse(C.MANIFEST.read_bytes())
    assert d["source"] == C.SCORE and d["model"] == C.P.PROFILE
    assert len({c["physics"] for c in d["cases"]}) == 15
    assert sum(c["narrow_miss"] for c in d["cases"]) == 14
    assert sum(c["worst"] for c in d["cases"]) == 1
    for c in d["cases"]:
        z = c["conditions"]["bands"]
        assert (z["radius_m"] <= 0.08 and z["endpoint_m"] > 0.08) == c["narrow_miss"]
        assert c["conditions"]["compound"]["exposures"] != z["exposures"]
    bad = next(c for c in d["cases"] if c["worst"])
    with pytest.raises(ValueError, match="mismatch"):
        C.expose({**bad, "physics": "different"}, "bands", d["factor"])
