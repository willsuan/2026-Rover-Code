"""Exercise real camera arrays and preserve the observed motion constraints."""

from __future__ import annotations
from collections import Counter
import io
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from grip_search.test_choose import approved
from . import landing as L, transfer as T, results as E


@pytest.fixture(scope="module")
def fixture():
    scene = T.T.Scene(41353000, "empty", "holes")
    meta, raw = scene.images()
    with np.load(io.BytesIO(raw)) as a:
        rgb, z = a["rgb"], a["depth"]
    return meta, rgb, z, T.R.prepare(meta, rgb, z)


def candidate(pair, n):
    d = approved(pair, n)
    pts = L.placement.background(L.clearance.cloud(pair), d.choice.pick)
    return replace(d, landing=replace(d.landing, obstacles=len(pts)))


def test_region_covers_measured_edges_and_empty_exclusions_do_not_change_landing(
    fixture,
):
    pair = fixture[-1].final
    q = L.M.G.reference(pair)
    xy = L.region(q)
    a, b = q.coordinates(*xy.T)
    assert np.isclose(max(abs(a)), 0.088) and np.isclose(max(abs(b)), 0.064)
    d = candidate(pair, 9)
    points = L.placement.background(L.clearance.cloud(pair), d.choice.pick)
    assert L.replan(d, points, xy[:0]) is d
    with pytest.raises(ValueError):
        L.replan(d, np.concatenate((points, xy)), xy)
    with pytest.raises(ValueError):
        L.replan(d, points, xy.reshape(-1))
    with pytest.raises(ValueError):
        L.replan(L.B.decline(d, "stop"), points, xy)


def test_preserve_every_obstacle_and_enumerate_bounded_turns(fixture, monkeypatch):
    d = candidate(fixture[-1].final, 9)
    points = np.array([[0.49, -0.126]])
    extra = np.array([[0.4, 0.15], [0.41, 0.14]])
    d = replace(d, landing=replace(d.landing, obstacles=len(points)))
    calls = []

    def inspect(x, pick, dest, turn, n):
        np.testing.assert_array_equal(x, np.concatenate([points, extra]))
        assert pick == d.choice.pick and dest == L.DESTINATION and n == len(calls)
        calls.append(turn)
        return L.placement.Landing(False, (0.0, 0.0), len(x), n + 1)

    monkeypatch.setattr(L.placement, "orientation", inspect)
    result = L.replan(d, points, extra)
    assert not result.proposed and result.reason == "placement_conflict"
    assert tuple(calls) == L.TURNS


@pytest.mark.parametrize("n", [5, 9])
@pytest.mark.parametrize("mode", ["blocked", "declined", "unsupported", "allow"])
def test_preserve_parent_and_observable_window(fixture, monkeypatch, n, mode):
    spec, rgb, z, rec = fixture
    pair = rec.initial if n == 5 else rec.final
    d = candidate(pair, n)
    if mode == "declined":
        d = L.B.decline(d, "identity")
    check = SimpleNamespace(decisions=dict.fromkeys(L.B.METHODS, d), status="retained")
    monkeypatch.setattr(L.B, "inspect", lambda *a: check)

    def see(views, images, depth):
        assert mode != "declined" and images.shape[1] == depth.shape[1] == n
        np.testing.assert_array_equal(images, rgb[:, :n])
        np.testing.assert_array_equal(depth, z[:, :n])
        if mode == "unsupported":
            raise ValueError("insufficient rays")
        b = L.M.G.reference(views)
        active = {k: np.zeros_like(L.M.REGION) for k in L.S.METHODS}
        if mode == "blocked":
            active["range"] = L.M.G.mask(b, d.choice.pick.chosen) & L.M.REGION
        return L.S.Observation(b, active)

    reader = SimpleNamespace(height_key="x", observe=see)
    previous = SimpleNamespace(key="x")
    actual = L.inspect(spec, rgb, z, None, previous, reader)
    assert actual.decisions["first"] == d
    for k in L.S.METHODS:
        proposal = actual.decisions[k + "_both"]
        assert proposal.frames == n
        if mode in ("unsupported", "declined") or (mode == "blocked" and k == "range"):
            assert not proposal.proposed
        else:
            assert proposal == actual.decisions[k] == d
    if mode == "allow":
        with pytest.raises(ValueError):
            L.inspect(spec, rgb, z, None, SimpleNamespace(key="y"), reader)
        with pytest.raises(ValueError):
            replace(
                actual,
                decisions={**actual.decisions, "range": replace(d, frames=n + 1)},
            )
        with pytest.raises(ValueError):
            replace(actual, veto={**actual.veto, "range": True})


def test_new_scene_sizes_and_independence():
    seen = set()
    for pilot in (True, False):
        for part, total in T.SIZES.items():
            fixtures = [
                T.fixture(part, j, pilot) for j in range(12 if pilot else total)
            ]
            if not pilot:
                counts = Counter(
                    (f.style, f.label if part == "negative" else f.case)
                    for f in fixtures
                )
                assert len(set(counts.values())) == 1
            for f in fixtures:
                assert f.seed not in seen
                seen.add(f.seed)
            with pytest.raises(ValueError):
                T.fixture(part, len(fixtures), pilot)


def trial(monkeypatch, fixture):
    d = candidate(fixture[-1].final, 9)
    other = replace(d, landing=replace(d.landing, obstacles=12, tested=9))
    choices = dict.fromkeys(L.METHODS, d)
    choices["region"] = other
    trials = []

    def fake(*args, **kwargs):
        trials.append(args[2])
        return dict(outcome="abstained", reason="bench_bounds")

    monkeypatch.setattr(T.T, "simulate", fake)
    outcomes = T.physics(T.T.Scene(41353000, "empty", "holes"), choices)
    assert len(trials) == 1
    assert outcomes["region"]["landing"]["tested"] == 9
    return dict(
        scene=dict(seed=41353000, label="pick"),
        capture="sample",
        parent="retained",
        stage="observed",
        initial_selection=True,
        veto=dict.fromkeys(L.S.METHODS, False),
        cells=dict.fromkeys(L.S.METHODS, 0),
        outcomes=outcomes,
    )


def test_unchanged_motion_requires_one_simulation(fixture, monkeypatch):
    row = trial(monkeypatch, fixture)
    y = T.vector(row)
    T.validate({"events": y[None]}, 1)
    report = E.summary([row], True)
    assert report["methods"]["first"]["failures"] == {"bench_bounds": 1}
    assert report["effects"]["range_minus_first"]["verified"]["mean"] == 0.0


@pytest.mark.parametrize(
    "fault",
    [
        "witness",
        "motion",
        "other",
        "timing",
        "contact",
        "identity",
        "lost",
        "prior",
        "trigger",
    ],
)
def test_reject_changed_result(fixture, monkeypatch, fault):
    row = trial(monkeypatch, fixture)
    x = row["outcomes"]["region"]
    if fault == "witness":
        x["verified"] = True
    elif fault == "motion":
        x["turn_rad"] = 1.0
    elif fault == "timing":
        x["frames"] = 5
    elif fault == "contact":
        x["unintended_contact"] = True
    elif fault == "identity":
        row["scene"]["label"] = "crossbar"
    elif fault == "other":
        x["transfer"] = "different"
    elif fault == "lost":
        x["lost"] = True
    elif fault == "prior":
        row["initial_selection"] = False
    else:
        row["veto"]["range"] = True
    with pytest.raises(ValueError):
        T.vector(row)
