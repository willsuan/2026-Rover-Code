"""An extra search cannot clear a shaft veto or create camera support."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from corridor_study import choice, paths, surface
from . import gate, geometry, planner, rescue, rescue_score, rescue_study, rescue_timing
from .test_planner import example, weights
from .test_results import entry


def scene(height=0.12):
    route = paths.Route(3.0, 0.0, 0.0)
    frame, prediction = example()
    mask = prediction.risk > 0.35
    mask[32:36, 38:43] = True
    boxes = np.array([[2.47, 0.46, 2.57, 0.51, height]])
    path = paths.geometry(route, np.zeros((1, 3))).path
    end = geometry.clearance(path[:, -1:], boxes)[0]
    plan = choice.Proposal(
        None, "terminal_clearance", 0, 1, float(end.min()), None, None, None, None, 20
    )
    return [
        route,
        np.zeros(3),
        planner.Review(plan, boxes, end, None, None, None),
        False,
        frame,
        mask,
        weights(),
    ]


def test_only_low_tires_can_receive_credit():
    gaps = np.array([[0.03, -0.060], [0.04, -0.055]])
    original = gaps.copy()
    boxes = np.array([[2.0, -0.4, 2.5, -0.3, 0.14], [2.0, 0.3, 2.5, 0.4, 0.141]])
    np.testing.assert_allclose(
        rescue.adjusted(gaps, boxes), [[0.03, 0.040], [0.04, -0.055]]
    )
    np.testing.assert_array_equal(gaps, original)
    assert not rescue.passes(gaps, boxes, 0.001)
    assert rescue.passes(gaps[:1], boxes[:1], 0.009)
    assert not rescue.passes(gaps[:1], boxes[:1], 0.011)
    assert not rescue.strict(gaps[:1], 0.009)
    assert not rescue.passes(np.array([[0.019, 0.18]]), boxes[:1], 0.0)


def test_preserve_vetoes_and_prior_choices_before_search():
    held = SimpleNamespace(held=True, reason="route_unobserved")

    def apply(plan, fallback=False):
        return rescue.select(
            None, None, SimpleNamespace(proposal=plan), fallback, None, None, None
        )

    assert apply(held).reason == "original_veto"
    assert apply(SimpleNamespace(held=False)).reason == "unchanged"
    assert (
        apply(SimpleNamespace(held=True, reason="no_swept_route"), True).reason
        == "fallback"
    )
    assert rescue_study.assign(held, rescue.Decision("unchanged")) == {}
    active = SimpleNamespace(held=False)
    result = rescue_study.assign(active, rescue.Decision("fallback"))
    assert (
        result["swept"] == "candidate"
        and result["strict"] == result["search"] == "selected"
    )
    with pytest.raises(ValueError):
        rescue_study.assign(held, rescue.Decision("fallback"))


def test_terminal_wheel_overlap_rechecks_shaft_and_exact_timing():
    pytest.importorskip("_swept_clearance")
    args = scene()
    trial = rescue.select(*args, native=False)
    assert trial.reason == "released" and not trial.strict
    view = trial.review
    assert view.proposal.support >= 0.48 and view.proposal.demand <= planner.BUDGET
    assert view.breakdown[:, 1].min() < 0
    check = gate.inspect(args[0], args[1], view.proposal, view.boxes, args[-1])
    assert (
        check.shaft >= rescue.RETAIN + check.sampling
        and check.tire >= -0.08 + check.sampling
    )
    rescue_score.audit_release(args[0], args[1], view, args[-1], False)
    bad = replace(view, proposal=replace(view.proposal, support=0.479))
    with pytest.raises(ValueError, match="veto"):
        rescue_score.audit_release(args[0], args[1], bad, args[-1], False)
    assert rescue.select(*scene(0.145), native=False).reason == "terminal_blocked"


def test_separate_bounded_search_failure_from_missing_observation(monkeypatch):
    pytest.importorskip("_swept_clearance")
    args = scene()
    args[4].field[1] = 0
    assert rescue.select(*args, native=False).reason == "missing_evidence"
    args = scene()
    monkeypatch.setattr(
        surface,
        "sweep",
        lambda seen, path, *a, **kw: SimpleNamespace(exposure=np.zeros(len(path))),
    )
    assert rescue.select(*args, native=False).reason == "route_unobserved"
    monkeypatch.setattr(rescue, "shortlist", lambda *a: (100, np.empty((0, 3))))
    assert rescue.select(*args, native=False).reason == "no_path"


def test_per_screen_difference_retains_unsimulated_requests():
    rows = [dict(id=str(i), original="", search={}, controls={}) for i in range(20)]
    for i, r in enumerate(rows[:10]):
        policies = {k: entry(i, declined=True) for k in rescue_study.POLICIES}
        if i < 6:
            policies["search"] = dict(
                entry(i, arrival=True),
                sweep=dict(margins=[[0.04, -0.03]], sampling=0.008),
            )
        r.update(
            original="terminal_clearance",
            search=dict(
                reason="released" if i < 6 else "no_path", candidates=20, strict=False
            ),
            controls=policies,
        )
    panel = rescue_score.table(rows)
    assert panel["screened"] == 20 and panel["triggered"] == 10
    score = panel["search_minus"]["fallback"]
    assert score["bootstrap"]["candidate_minus_reference"]["success"]["mean"] == 0.6
    assert (
        score["screened_bootstrap"]["candidate_minus_reference"]["success"]["mean"]
        == 0.3
    )
    assert rescue_score.verdict(panel, "fallback")
    rows[1]["controls"]["search"]["outcome"].update(success=False, strike=True)
    assert not rescue_score.verdict(rescue_score.table(rows), "fallback")


def test_timing_median_before_tail_percentiles():
    timings = np.array([[[4, 1], [8, 3], [90, 6]], [[2, 0.5], [6, 4], [10, 5]]]) * 1e6
    info = rescue_timing.describe(timings, ["E/0", "F/0"])
    assert info["wall"]["p50_ms"] == 7 and info["wall"]["worst_id"] == "E/0"
    assert (
        info["thread_cpu"]["worst_ms"] == 4 and info["thread_cpu"]["worst_id"] == "F/0"
    )
