"""Check that extra vetoes preserve the exact sensing window and action."""

from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from . import policy as P, screen as S, transfer as T, results, archive
from .test_screen import dummy_net


@pytest.fixture(scope="module")
def rule():
    return S.Rule(dummy_net(), 2.0, 1.0)


def test_filter_reuses_only_available_candidates(rule):
    a = P.Assessment("adaptive", "", S.Scores(3.0, 0.3))
    b = P.Assessment("current", "", S.Scores(1.0, 0.5))
    out = P.filter_choices(rule, a, b)
    assert out == dict(
        height=None,
        cnn="adaptive",
        combined=None,
        height_alternate="current",
        cnn_alternate="adaptive",
        combined_alternate="current",
    )
    for issue in ("other_window", "missing_coverage", "parent_declined"):
        assert (
            P.filter_choices(rule, a, replace(b, cause=issue))["combined_alternate"]
            is None
        )
    for issue in ("parent_declined", "registration_unavailable", "missing_coverage"):
        assert all(
            v is None
            for v in P.filter_choices(rule, replace(a, cause=issue), b).values()
        )


def choice(proposed=True, frames=5, scores=None):
    return SimpleNamespace(
        proposed=proposed,
        frames=frames,
        choice=SimpleNamespace(pick=SimpleNamespace(chosen=scores)),
    )


def test_no_inference_or_substitution_on_parent_hold(rule):
    parent = {"adaptive": choice(False), "current": choice(True)}
    out = P.review(rule, None, parent)
    assert not any(out["retained"].values())
    assert set(out["status"].values()) == {"parent_declined"}


def test_frame_alignment_and_conditional_substitution(rule, monkeypatch):
    proof = SimpleNamespace(measure=lambda x: x)
    obs = SimpleNamespace(initial=object(), final=object())
    seen = []

    def observe(self, pair):
        seen.append(pair)
        return proof

    monkeypatch.setattr(S.Rule, "observe", observe)
    for t in (5, 9):
        parent = {
            "adaptive": choice(True, t, S.Scores(3.0, 2.0)),
            ("longer" if t == 9 else "current"): choice(True, t, S.Scores(0.0, 0.5)),
        }
        result = P.review(rule, obs, parent)
        assert result["retained"]["combined"] is None
        assert result["retained"]["combined_alternate"] == (
            "current" if t == 5 else "longer"
        )
        assert seen[-1] is (obs.initial if t == 5 else obs.final)
    parent["longer"].frames = 5
    assert not any(P.review(rule, obs, parent)["retained"].values())


def test_sensor_failure_abstains(rule, monkeypatch):
    def fail(self, pair):
        raise ValueError("missing region")

    monkeypatch.setattr(S.Rule, "observe", fail)
    out = P.review(
        rule, SimpleNamespace(initial=0), {"adaptive": choice(), "current": choice()}
    )
    assert out["status"]["height"] == "registration_unavailable"
    assert not any(out["retained"].values())


@pytest.mark.parametrize(
    "failure", ("other", "absent", "timing", "missing_veto", "bypass")
)
def test_reject_unsupported_transfer_join(failure):
    out = dict(
        proposed=True,
        verified=True,
        frames=5,
        unintended_contact=False,
        wrong_tool=False,
    )
    parent = {"adaptive": out, "current": out.copy()}
    keep = dict.fromkeys(P.ARMS, "adaptive")
    keep["height_alternate"] = "current"
    comparison = dict(retained=keep, status={"height": "veto"})
    keep["height"] = None
    x = T.reductions(comparison, parent)
    T.validate({"events": x[None]}, 1)
    assert x[0, 1] == 1 and x[1].sum() == 0
    if failure == "other":
        keep["height_alternate"] = "fine"
    if failure == "absent":
        parent["current"]["proposed"] = False
    if failure == "timing":
        parent["current"]["frames"] = 9
    if failure == "missing_veto":
        comparison["status"]["height"] = "retained"
    if failure == "bypass":
        keep["height"] = "current"
    with pytest.raises(ValueError):
        T.reductions(comparison, parent)


def test_independent_transfer_and_veto_counts():
    events = np.zeros((3, len(T.METHODS), len(T.VALUES)), dtype="u1")
    events[0, :, 0] = 1
    events[0, :, 1] = 1
    events[1, 0, 0] = events[1, 0, 2] = 1
    events[2, 0, 0:2] = 1
    T.validate({"events": events}, 3)
    compare = results.paired(events)["combined"]
    assert compare["contact"]["fewer"] == 1 and compare["verified"]["fewer"] == 1
    assert compare["attempt"]["rate_difference"] == -2 / 3
    events[0, 0, 2] = 1
    with pytest.raises(ValueError):
        T.validate({"events": events}, 3)


def test_shared_rgbd_reader_recovers_identical_features():
    import io
    from grasp_revisit import recording, trial
    from . import geometry as G

    item = trial.Scene(49560006, "low", "clear")
    spec, payload = item.images()
    with np.load(io.BytesIO(payload), allow_pickle=False) as obj:
        observed = recording.prepare(spec, obj["rgb"], obj["depth"])
    views, _ = archive.images(item, (5, 9))
    for n, pair in ((5, observed.initial), (9, observed.final)):
        frame, raw = G.measure(pair)
        other, reconstructed = G.measure(views[n])
        assert frame == other
        np.testing.assert_array_equal(raw, reconstructed)
