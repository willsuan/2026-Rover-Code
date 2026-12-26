"""Separate harmless probability differences from changed physical decisions."""

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from rover_replay.records import digest, canonical
from .. import assessment, corpus, screening
from . import reconcile
from .test_decision import specimen, review, table


def setup_pair(width=0.2):
    r = review()
    t = specimen()
    p = r.forecast
    q = p.probability.copy()
    q[0, 2] = width
    support = r.supported[None]
    strip = r.strip[None]
    actual = p.state.copy()
    hit = np.zeros((1, 7), bool)
    hit[0, 2] = True
    other = replace(p, probability=q)
    flags = screening.masks(p, strip, support, table(t), t.name, 1)
    return t, p, other, flags, support, strip, actual, hit


def test_risk_boundary_affected_outcomes_and_conservative_gate():
    comparison = reconcile.compare(*setup_pair())
    assert comparison["risk_changes"] == 1 and comparison["probability_ties"] == 2
    for tag in ("margin", "strict"):
        changes = comparison[tag]
        assert changes["struck_dropped"] == 1 and changes["added"] == 0
        assert changes["choices"]["latent"]["changed"] == 5
        assert (
            changes["choices"]["direct"]["primary"]["transitions"]["strike"]["lost"]
            == 1
        )
    before = reconcile.compare(*setup_pair(0.1999995))
    assert before["strict"]["dropped"] == 0 and before["margin"]["dropped"] == 1


def test_zero_support_and_margin_can_only_veto():
    g, p, q, flags, s, h, y, c = setup_pair(0.1999995)
    support = np.zeros_like(s)
    empty = {k: np.zeros_like(v) for k, v in flags.items()}
    result = reconcile.compare(g, p, q, empty, support, h, y, c)
    for tag in ("strict", "margin"):
        entry = result[tag]["choices"]["endpoint"]
        assert entry["primary"]["replay"]["holds"] == 1
        assert entry["offset"]["replay"]["strikes"] == 0
    other = dict(
        guarded=flags["guarded"], height=flags["height"], screen=flags["screen"]
    )
    switched = replace(q, probability=np.ones_like(q.probability))
    result = reconcile.compare(g, p, switched, other, s, h, y, c)
    assert (
        result["strict"]["choices"]["endpoint"]["offset"]["transitions"]["held"][
            "gained"
        ]
        == 4
    )


def test_all_reference_decisions_bound_including_ties():
    args = setup_pair(0.1)
    g, p, q, flags, s, h, y, c = args
    z = {"student." + stage + "1.admitted": v.copy() for stage, v in flags.items()}
    for m, v in p.ranks().items():
        z["student.guarded1." + m] = assessment.decide(v, flags["guarded"]).astype("i1")
    reconcile.compare(*args, z)
    for key, v in z.items():
        with pytest.raises(ValueError, match="trace disagrees"):
            reconcile.compare(*args, {**z, key: v.astype("i4")})
    z["student.guarded1.direct"][0, 4] = -1
    with pytest.raises(ValueError):
        reconcile.compare(*args, z)


def test_mismatched_reference_evidence(tmp_path: Path):
    source = dict(source="a", observations="b")
    forecasts = corpus.encode(dict(physical=np.ones((1, 7, 4, 5), "f")))
    traces = corpus.encode(dict(permitted=np.ones((1, 7), bool)))
    doc = dict(
        version="action-evaluation-1",
        name="test",
        part="test",
        fault="clean",
        video="fp32",
        models="lock",
        calibration="gate",
        source={**source, "frozen": "h"},
        forecasts=digest(forecasts),
        actions=digest(traces),
    )
    data = canonical(doc)
    for key, payload in (
        ("summary.json", data),
        ("outcomes.npz", forecasts),
        ("actions.npz", traces),
    ):
        (tmp_path / key).write_bytes(payload)

    def check(key=digest(data), gate="gate"):
        return reconcile.validate_base(
            tmp_path, key, "test", "test", "clean", "lock", gate, source
        )

    assert check()[-1]["permitted"].all()
    with pytest.raises(ValueError):
        check("new")
    with pytest.raises(ValueError):
        check(gate="old")
    (tmp_path / "actions.npz").write_bytes(forecasts)
    with pytest.raises(ValueError):
        check()
    with pytest.raises(ValueError):
        reconcile.arrangement("geometry_bf16")


def test_both_modes_and_never_use_last_action_for_hold():
    g, p, q, flags, s, h, y, c = setup_pair()
    assert reconcile.arrangement("geometry_no_wheels") == ("geometry", "no_wheels")
    assert reconcile.arrangement("dev_no_wheels") == ("dev", "no_wheels")
    assert set(reconcile.names("no_wheels")) == {"no_wheels"}
    x = reconcile.batch([q, p])
    np.testing.assert_array_equal(x.probability[0], q.probability[0])
    c[0, 6] = True
    allowed = np.zeros_like(s)
    scores, traces = reconcile.mechanism(allowed, p, y, c)["endpoint"]
    assert scores["primary"]["strikes"] == 0
    assert (traces["selected"] == -1).all()
