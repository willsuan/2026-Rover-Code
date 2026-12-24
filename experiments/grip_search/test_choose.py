"""Use measured images for geometry and isolated stubs for decision faults."""

from __future__ import annotations
from collections import Counter
from dataclasses import replace
import io
from types import SimpleNamespace
import numpy as np
import pytest

from grasp_revisit import recording as R, trial as T, policy as P
from grip_depth import active as A, placement
from low_obstacles import screen as S
from . import choose as B, review


def test_cover_offsets_without_exceeding_previous_limit():
    prior = A.shifts(True, True)
    assert B.OFFSETS[: len(prior)] == prior
    assert len(B.OFFSETS) == len(set(B.OFFSETS)) == 25
    assert {round(x * 1000) for x in B.OFFSETS} == {
        0,
        *range(10, 33, 2),
        *range(-32, -9, 2),
    }


@pytest.fixture(scope="module")
def observed():
    spec, raw = T.Scene(41353000, "empty", "holes").images()
    with np.load(io.BytesIO(raw)) as data:
        return R.prepare(spec, data["rgb"], data["depth"])


def approved(pair, n=5):
    anchor = A._reading(pair[0])
    choice = A.Choice(A.Pick(anchor, anchor, 1.0), "observed", 0.71)
    landing = placement.Landing(True, (0.0, 0.0), 0, 1)
    return P.Inspection(
        n, choice, landing, "observed", "observed" if n == 5 else "clearance"
    )


class Evident:
    @staticmethod
    def measure(reading):
        return S.Scores(0.0, 0.0)


class Model:
    cutoff = 0.0

    def field(self, crop):
        return np.ones((11, 11), np.float32)


MODELS = SimpleNamespace(surface=Model())
RULE = S.Rule(None, 3.0, 0.0)


def test_geometry_remeasured_reciprocal_and_distinct(observed):
    counts = Counter()
    assert not list(
        B.candidates(
            observed.initial,
            observed,
            approved(observed.initial),
            MODELS,
            Evident(),
            RULE,
            counts,
        )
    )
    assert counts["sweep"] and sum(counts.values()) == 50
    pair = observed.final
    parent = approved(pair, 9)
    counts = Counter()
    proposals = list(
        B.candidates(pair, observed, parent, MODELS, Evident(), RULE, counts)
    )
    assert proposals and counts["available"] == len(proposals)
    assert sum(counts.values()) == 50
    seen = set()
    for v in proposals:
        d = v.inspection
        assert d.proposed and d.frames == 9 and d.choice.identity == 0.71
        p = d.choice.pick
        x = p.chosen
        assert (x.index, x.pixel) not in seen
        seen.add((x.index, x.pixel))
        assert p.anchor == A._reading(pair[x.index])
        assert abs(B.shift(p)) <= 0.034
        assert B.C.check(B.C.cloud(pair), x).outcome == "clear"
        assert A._other_pixel(x, pair[1 - x.index])
    best = max(proposals, key=lambda x: x.merit)
    assert abs(B.shift(best.inspection.choice.pick) - 0.024) == min(
        abs(B.shift(q.inspection.choice.pick) - 0.024) for q in proposals
    )


@pytest.mark.parametrize(
    "gate", ["prior", "sweep", "coverage", "height", "reciprocal", "surface", "landing"]
)
def test_all_gates_can_still_veto(observed, gate, monkeypatch):
    p = approved(observed.final, 9)
    ev = Evident()

    def fail(*args, **kwargs):
        raise ValueError("insufficient")

    if gate == "prior":
        monkeypatch.setattr(P, "prior_evidence", lambda *a: 4)
    elif gate == "sweep":
        monkeypatch.setattr(B.C, "check", lambda *a: SimpleNamespace(outcome="blocked"))
    elif gate == "coverage":
        monkeypatch.setattr(ev, "measure", fail)
    elif gate == "height":
        monkeypatch.setattr(ev, "measure", lambda *_: S.Scores(3.1, 0.0))
    elif gate == "reciprocal":
        monkeypatch.setattr(A, "_other_pixel", fail)
    elif gate == "surface":
        monkeypatch.setattr(B.C, "supported", lambda *_: float("nan"))
    elif gate == "landing":
        monkeypatch.setattr(
            placement, "search", lambda *a, **k: replace(p.landing, allowed=False)
        )
    counts = Counter()
    assert not list(B.candidates(observed.final, observed, p, MODELS, ev, RULE, counts))
    assert sum(counts.values()) == 50 and counts[gate] > 0


def test_no_extension_of_ineligible_or_moving_capture(observed, monkeypatch):
    p = approved(observed.final, 9)
    for change in (
        replace(p, frames=8),
        replace(p, first="identity"),
        replace(p, reason="unsupported"),
    ):
        with pytest.raises(ValueError):
            list(
                B.candidates(
                    observed.final, observed, change, MODELS, None, RULE, Counter()
                )
            )
    for r in [replace(observed, missing=0.15), observed]:
        if r is observed:
            monkeypatch.setattr(P, "aligned", lambda *a: False)
        with pytest.raises(ValueError):
            list(B.candidates(observed.final, r, p, MODELS, None, RULE, Counter()))


@pytest.mark.parametrize(
    "mode", ["retained", "parent_declined", "uncalibrated", "unsupported"]
)
def test_no_alternative_without_a_positive_veto(observed, monkeypatch, mode):
    d = approved(observed.initial)
    if mode == "parent_declined":
        d = B.decline(d, "identity")

    def observe(self, pair):
        assert pair is observed.initial and mode != "parent_declined"
        if mode == "unsupported":
            raise ValueError("unmeasured")
        return Evident()

    monkeypatch.setattr(S.Rule, "observe", observe)
    monkeypatch.setattr(R, "compare", lambda *_: {"adaptive": d})
    monkeypatch.setattr(B, "candidates", lambda *_: pytest.fail("alternative"))
    rule = replace(RULE, height=None) if mode == "uncalibrated" else RULE
    result = B.inspect(observed, None, rule)
    assert result.status == mode and not result.counts
    for k, v in result.decisions.items():
        assert v is d if k == "adaptive" or mode == "retained" else not v.proposed


@pytest.mark.parametrize("other_frames", [5, 9])
def test_original_offer_kept_only_in_same_window(observed, monkeypatch, other_frames):
    d = approved(observed.initial)
    other = approved(observed.final, other_frames)
    monkeypatch.setattr(R, "compare", lambda *_: {"adaptive": d, "current": other})

    def measure(reading):
        return S.Scores(4.0 if reading is d.choice.pick.chosen else 1.0, 0.0)

    monkeypatch.setattr(S.Rule, "observe", lambda *_: SimpleNamespace(measure=measure))
    monkeypatch.setattr(B, "candidates", lambda *_: ())
    result = B.inspect(observed, None, RULE)
    assert result.status == "veto"
    assert not result.decisions["height"].proposed
    for k in ("first", "alternate", "balance"):
        assert (result.decisions[k] is other) == (other_frames == 5)
        assert result.decisions[k].proposed == (other_frames == 5)


def test_recorded_diagnostic_never_exports_a_pose(tmp_path, observed, monkeypatch):
    R.fixture(tmp_path, 41353000, "holes", "empty", "pick")
    d = approved(observed.initial)
    monkeypatch.setattr(R, "compare", lambda *_: {"adaptive": d})
    monkeypatch.setattr(S.Rule, "observe", lambda *_: Evident())
    out = review.review(tmp_path, SimpleNamespace(profiles={}), RULE)
    assert out["approval"] is False and out["scope"] == "offline-diagnostic"
    for v in out["decisions"].values():
        assert set(v["proposal"]) == {
            "pixel",
            "view",
            "surface_score",
            "measured_shift_mm",
        }
        assert set(v["landing"]) == {"allowed", "tested", "obstacles"}
    (tmp_path / "frames.npz").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        review.read(tmp_path)
