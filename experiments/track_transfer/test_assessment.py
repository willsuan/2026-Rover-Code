"""Keep the reserved decision separate from metric computation and rendering."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from rover_replay.records import canonical, digest
from . import assessment as a, predict, train, study, network
from .test_motion import data


def test_balanced_groups_when_one_file_is_longer():
    base = np.array([1.0, 1, 1, 1, 9])
    predicted = np.array([0.0, 0.0, 0.0, 0.0, 14.0])
    group = np.array([1, 1, 1, 1, 2])
    x = a.compare(base, predicted, group)
    assert x["gain_m"] == pytest.approx(-0.2)
    assert x["file_gain_m"] == -2
    assert x["wins"] == 4 and x["wins_by_file"] == 1
    assert x["interval_m"] == [-5, 1] and x == a.compare(base, predicted, group)
    assert a.compare(base, predicted, group * 0)["interval_m"] is None
    assert a.compare(base[:0], predicted[:0], group[:0]) is None
    with pytest.raises(ValueError, match="matched"):
        a.compare(base, predicted[:-1], group)


def test_yaw_wrap_and_no_promise_beyond_calibration():
    dummy = np.zeros((3, 20, 3))
    reference = dummy.copy()
    reference[:, -1, 2] = np.pi - 0.01
    dummy[:, -1, 2] = -np.pi + 0.01
    dummy[:, -1, 0] = [1, 3, 4]
    x = a.errors(dummy, reference)
    np.testing.assert_allclose(x[:, 1], 0.02, atol=1e-8)
    np.testing.assert_allclose(x[:, 2], x[:, 0] / 20)
    levels = a.development_band(x[:, 0], np.zeros(3))
    assert levels["fixed_m"] == 4
    v = a.coverage(np.array([3.0, 4.0, 9.0]), np.zeros(3), levels)
    assert v["scaled_coverage"] == 2 / 3 and v["fixed_coverage"] == 2 / 3
    with pytest.raises(ValueError, match="disagreement"):
        a.scale(np.array([-1.0]))


def test_single_decision_and_fixed_pair():
    def summary(mean, tail):
        return dict(all=dict(mean=dict(endpoint_m=mean), p95_m=tail))

    gravel = dict(
        chosen=["lag", "direct"],
        comparisons={"chosen": dict(all=dict(interval_m=[0.03, 0.07]))},
        results={"lag": summary(0.25, 0.5), "direct": summary(0.2, 0.52)},
    )
    grass = dict(gravel)
    assert a.decision("direct", "lag", gravel, grass)["advance"]
    worse = dict(
        gravel, results={"lag": summary(0.1, 0.5), "direct": summary(0.20, 0.51)}
    )
    assert not a.decision("direct", "lag", gravel, worse)["advance"]
    tail = dict(
        gravel, results={"lag": summary(0.25, 0.4), "direct": summary(0.2, 0.5)}
    )
    assert not a.decision("direct", "lag", tail, grass)["advance"]
    with pytest.raises(ValueError, match="selection"):
        a.decision("physical", "lag", gravel, grass)
    assert a.select({"y": summary(1.0, 1.0), "a": summary(1.0, 1.0)}, ("y", "a")) == "a"


def test_frozen_roster_and_shifted_plans_on_synthetic_panel(tmp_path):
    train.setup(train.SEEDS[0])
    panel = data()
    fits = train.anchors(panel)
    networks = {
        k: [network.Predictor(design).eval() for _ in train.SEEDS]
        for k, design in network.DESIGNS.items()
    }
    roster = predict.Roster(*train.readers(fits), networks, dict(input="fixture"))
    phase = replace(panel, split="dev")
    out, raw = study.evaluate(roster, phase, "observed")
    assert set(out["results"]) == set(predict.CONTROLS + predict.LEARNED)
    study.save_run(tmp_path, "source", out, raw, False)
    study.save_run(tmp_path, "source", out, raw, True)
    for case in study.FAULTS:
        altered, comparison = study.evaluate(roster, phase, case, decision=out)
        assert out["chosen"] == altered["chosen"]
        delta = study.sensitivity(raw, comparison, altered["results"])
        if case == "odometry":
            assert delta["inertial"]["all"]["gain_m"] == 0
        if case == "shift":
            assert delta["hold"]["all"]["gain_m"] == 0
            assert delta["direct"]["altered"]["n"] > 0
    off, _ = study.evaluate(
        roster, replace(phase, active=False), "unsupported", decision=out
    )
    assert off["declines"] == len(panel)
    with pytest.raises(ValueError, match="mode"):
        study.evaluate(roster, phase, "unsupported", decision=out)
    with pytest.raises(ValueError, match="development"):
        study.evaluate(roster, replace(panel, split="gravel"), "observed")


def test_manifest_binding_and_uncertainty():
    roster = SimpleNamespace(identity={"fit": "digest"})
    band = dict(fixed_m=0.11, multiplier=2.0)
    d = dict(
        format=study.KIND,
        source=study.source(),
        inputs=roster.identity,
        chosen=["lag", "teacher"],
        reference="a" * 64,
        bands={k: band for k in predict.LEARNED},
    )
    raw = canonical(d)
    assert study.validate(raw, digest(raw), roster) == d
    for key, value in (
        ("source", {}),
        ("chosen", ["lag", "hold"]),
        ("inputs", {}),
        ("bands", {}),
    ):
        b = canonical(dict(d, **{key: value}))
        with pytest.raises(ValueError, match="selection"):
            study.validate(b, digest(b), roster)
    with pytest.raises(ValueError, match="selection"):
        study.validate(raw, "d" * 64, roster)
    band["fixed_m"] = -1.0
    b = canonical(d)
    with pytest.raises(ValueError, match="uncertainty"):
        study.validate(b, digest(b), roster)
