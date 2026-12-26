"""Paired interventions and independent sensor-refusal contracts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from . import faults, tail
from .test_precision import proposal


def test_geometry_check_is_veto_only_and_requires_both_views(monkeypatch):
    views = tuple(SimpleNamespace(index=i) for i in range(2))
    d = replace(proposal(), frames=5)
    depth = np.full((2, 5, 160, 160), 0.7, np.float32)
    monkeypatch.setattr(faults.clearance, "cloud", lambda pair: pair[0].index)
    blocked = set()

    def check(index, _):
        return faults.clearance.Clearance(
            "blocked" if index in blocked else "clear", 0, 16, 0
        )

    monkeypatch.setattr(faults.clearance, "check", check)
    ok = tail.Offset(0.01, 0.001)
    assert faults.veto(d, ok, views, depth, 0.0)[0] is d
    assert not faults.veto(d, None, views, depth, 0.0)[0].proposed
    assert not faults.veto(d, tail.Offset(0.05, 0.0), views, depth, 0.0)[0].proposed
    blocked.add(1)
    declined, _ = faults.veto(d, ok, views, depth, 0.0)
    assert not declined.proposed and declined.reason == "per_eye_clearance"
    assert faults.veto(declined, ok, views, depth, 0.0)[0] is declined
    with pytest.raises(ValueError, match="partial range"):
        faults.veto(d, ok, views[:1], depth, 0.0)


def test_camera_outage_and_neutral_control(monkeypatch):
    assert faults.observe(None, None, None, None) == (
        None,
        {"reason": "missing_images"},
    )
    depth = np.ones((2, 9, 160, 160), np.float32)
    b = SimpleNamespace(bundle=None, thresholds=None, offsets=None)
    original = proposal()

    def inspect(spec, rgb, z, *readers):
        assert (rgb == 127).all() and z is depth
        assert len(spec["sha256"]) == 64
        return SimpleNamespace(choices={"placed": original})

    monkeypatch.setattr(faults.P, "inspect", inspect)
    assert faults.observe({}, None, depth, b)[0]["no_rgb"] is original


def test_sensor_groups_have_independent_seeds():
    used = set()
    for pilot in (True, False):
        for group, n in faults.SIZES.items():
            cases = [faults.fixture(group, i, pilot) for i in range(12 if pilot else n)]
            for case in cases:
                assert case.seed not in used and case.seed >= 1284100000
                used.add(case.seed)
                assert (case.label == "pick") != (group == "negative")
    assert len(used) == sum(faults.SIZES.values()) + 36
