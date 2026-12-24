"""Preserve the parent, earlier vetoes, physical parameters and release evidence."""

from __future__ import annotations
from dataclasses import replace
import io
from types import SimpleNamespace
import copy
import numpy as np
import pytest
from rover_replay.records import canonical, digest
from . import sites as S, site_archive as A, height_trial as H, site_results as E
from .test_landing import candidate


@pytest.fixture(scope="module")
def data():
    item = H.T.Scene(41353000, "empty", "holes")
    spec, raw = item.images()
    with np.load(io.BytesIO(raw)) as d:
        rgb, z = d["rgb"], d["depth"]
    return item, spec, rgb, z, S.R.prepare(spec, rgb, z)


@pytest.mark.parametrize("frames", [5, 9])
@pytest.mark.parametrize(
    "mode", ["success", "blocked", "unsupported", "none", "collision", "skipped"]
)
def test_veto_applies_to_every_new_candidate(data, frames, mode, monkeypatch):
    _, spec, rgb, z, r = data
    pair = r.initial if frames == 5 else r.final
    parent = candidate(pair, frames)
    old = parent.choice.pick
    reading = replace(old.chosen, pixel=(61, 66))
    alternative = replace(
        parent, choice=replace(parent.choice, pick=replace(old, chosen=reading))
    )
    veto = dict(temporal=False, range=False, color=mode != "skipped")
    earlier = dict.fromkeys(S.L.METHODS, parent)
    if veto["color"]:
        earlier["color_both"] = S.B.decline(parent, "pickup_veto")
    x = S.L.Result("observed", "retained", earlier, dict.fromkeys(veto, 1), veto, True)
    monkeypatch.setattr(S.L, "inspect", lambda *args: x)

    def overlap(k, reading):
        assert k == "color"
        if reading == old.chosen:
            return True
        if mode == "unsupported":
            raise ValueError("unobserved")
        return mode == "blocked"

    def observe(pair, a, b):
        assert mode != "skipped" and a.shape[1] == b.shape[1] == frames
        np.testing.assert_array_equal(a, rgb[:, :frames])
        np.testing.assert_array_equal(b, z[:, :frames])
        return SimpleNamespace(
            veto=overlap, obstacles=lambda k: np.array([[0.49, -0.126]])
        )

    def options(pair, record, passed, *args):
        assert passed == parent and passed.frames == frames
        if mode != "none":
            yield SimpleNamespace(inspection=parent)
            yield SimpleNamespace(inspection=alternative)

    def placement(d, points, extra):
        assert d == alternative and mode in ("success", "collision")
        np.testing.assert_array_equal(extra, [[0.49, -0.126]])
        return d if mode == "success" else S.B.decline(d, "landing")

    monkeypatch.setattr(S.B, "candidates", options)
    monkeypatch.setattr(S.L, "replan", placement)
    result = S.inspect(
        spec,
        rgb,
        z,
        None,
        SimpleNamespace(observe=lambda pair: object()),
        SimpleNamespace(observe=observe),
    )
    assert result.decisions["color_search"] == (
        alternative if mode == "success" else earlier["color_both"]
    )
    for k in ("temporal", "range"):
        assert result.attempts[k] == 0 and result.decisions[k + "_search"] == parent
    assert result.attempts["color"] == (0 if mode in ("none", "skipped") else 2)


def test_cannot_select_failed_grip_again(data):
    d = candidate(data[-1].initial, 5)
    failed = S.B.decline(d, "pickup_veto")
    earlier = dict.fromkeys(S.L.METHODS, d)
    earlier["color_both"] = failed
    veto = dict(temporal=False, range=False, color=True)
    original = S.L.Result(
        "observed", "retained", earlier, dict.fromkeys(veto, 1), veto, True
    )
    new = dict.fromkeys(S.METHODS, d)
    new["color_both"] = failed
    with pytest.raises(ValueError, match="unchanged grip"):
        S.Alternatives(original, new, dict.fromkeys(veto, 1), {})


def test_zero_offset_parity_and_no_change_to_fixture(data):
    item = data[0]
    d = candidate(data[-1].initial, 5)
    ref = H.T.simulate(item, d.choice.pick, d.landing)
    assert digest(canonical(H.vertical(item, d, 0.0))) == digest(canonical(ref))
    high = H.vertical(item, d)
    for key in (
        "mass_kg",
        "friction",
        "source",
        "width_m",
        "fixed_blocks",
        "calibration_sha256",
        "effort_setpoint_n",
    ):
        assert ref[key] == high[key]
    np.testing.assert_allclose(
        np.subtract(high["placement_target"], ref["placement_target"]), [0, 0, H.HEIGHT]
    )
    for v in (-0.001, 0.001, 0.004, np.nan):
        with pytest.raises(ValueError):
            H.vertical(item, d, v)


def test_no_motion_with_wrong_identity(data, monkeypatch):
    d = candidate(data[-1].initial, 5)
    item = A.fixture("negative", 0, True)
    monkeypatch.setattr(H.T, "simulate", lambda *args: pytest.fail("negative moved"))
    monkeypatch.setattr(H, "vertical", lambda *args: pytest.fail("negative moved"))
    x = H.simulate(item, dict.fromkeys(S.METHODS, d))
    assert all(
        v["wrong_tool"] and not v["verified"] and not v["mechanical"]
        for v in x.values()
    )


def test_effects_and_inconsistent_records(data):
    d = candidate(data[-1].initial, 5)
    old = S.B.decline(d, "pickup_veto")
    decisions = dict.fromkeys(S.METHODS, d)
    decisions["color_both"] = old
    rows = H.simulate(data[0], decisions)
    row = dict(
        stage="observed",
        attempts=dict(temporal=0, range=0, color=2),
        veto=dict(temporal=False, range=False, color=True),
        capture="abc",
        scene=dict(label="pick"),
        cells=dict(temporal=1, range=1, color=1),
        outcomes=rows,
    )
    vector = A.vector(row)
    A.validate(dict(events=vector[None]), 1)
    doc = E.summary([row], True)
    assert doc["effects"]["color_search_minus_color_both"]["proposed"]["gains"] == 1
    for arm, key, value in [
        ("raised", "site", "a" * 64),
        ("color", "turn_rad", 80),
        ("raised_search", "delta_m", 0.0),
        ("color_both", "proposed", True),
        ("range_search", "frames", 9),
        ("color_search", "unintended_contact", True),
    ]:
        bad = copy.deepcopy(row)
        bad["outcomes"][arm][key] = value
        with pytest.raises(ValueError):
            A.vector(bad)


def test_disjoint_seeds():
    values = []
    for demo in (False, True):
        for k, n in A.T.SIZES.items():
            for i in range(12 if demo else n):
                values.extend(
                    [A.fixture(k, i, demo).seed, A.T.fixture(k, i, demo).seed]
                )
    assert len(set(values)) == len(values)
