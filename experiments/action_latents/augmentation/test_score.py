"""Decision checks independent of any measured calibration or held examples."""

from dataclasses import replace
import numpy as np
import torch
import pytest

from rover_replay.records import canonical, digest
from .. import assessment as a, forecast, screening, table, corpus
from . import contrast as c, score, optimize


def panel(n=116):
    start = np.arange(n)
    # Every scene has an event and some alternatives. Only the center is near the goal.
    pose = np.zeros((n, 7, 4, 5), dtype=float)
    pose[..., 0] = np.linspace(0.3, 1.2, 4)
    pose[:, :, -1, 1] = np.linspace(-0.45, 0.45, 7)
    hit = np.zeros((n, 7), dtype=bool)
    hit[start, start % 7] = True
    risk = 0.88 * hit + 0.01
    support = np.ones_like(hit)
    support[1] = False
    raw = dict(risk=risk, support=support, link=risk * 2)
    d = table.Table(
        dict(history=torch.zeros(n, 20, 9), prior=torch.from_numpy(pose)),
        dict(
            contact=torch.from_numpy(hit),
            physical=torch.from_numpy(pose),
            stamp=torch.as_tensor(np.where(hit, 100, 65535)),
        ),
        {},
        "dev",
        "clean",
    )
    p = forecast.Panel(raw, d)
    model = a.Forecast(pose, risk)
    models = dict.fromkeys(optimize.ARMS, model)
    return p, models


def test_start_bootstrap_matches_literal_resampling():
    n, draws = 45, 201
    v = np.arange(n, dtype=float) ** 2
    first = {"a": {"loss": v}, "b": {"loss": v / 2}}
    r = c.paired(first, [("a", "b")], draws=draws, seed=9)["a-b"]["loss"]
    idx = np.random.default_rng(9).integers(n, size=(draws, n))
    values = (v / 2)[idx].mean(1)
    assert r["increased"] == 44 and r["decreased"] == 0
    np.testing.assert_allclose([r["lo"], r["hi"]], np.quantile(values, [0.025, 0.975]))
    np.testing.assert_allclose(r["delta"], v.mean() / 2)
    for bad in (v[:-1], np.full_like(v, float("inf")), v.reshape(n, 1)):
        with pytest.raises(ValueError):
            c.paired(dict(first, a={"loss": bad}), [("a", "b")])
    with pytest.raises(ValueError):
        c.paired(first, [("a", "a")])


def test_same_thresholds_refusals_and_bootstrap_denominators():
    p, models = panel()
    gate = p.references()[1].probability
    cuts = screening.calibrate(models, gate, p.support, p.actual, p.hit)
    analysis, packed = score.record(p, models, calibration=cuts)
    decisions = analysis["models"]["mirror"]["decisions"]
    assert decisions["primary"]["holds"] == 1
    assert decisions["primary"]["strikes"] == 0
    assert decisions["primary"]["useful"] == 115
    assert decisions["primary"]["requests"] == 116
    assert all(
        v["delta"] == v["lo"] == v["hi"] == 0
        for v in analysis["paired"]["flow-mirror"].values()
    )
    assert not c.better(analysis["paired"]["flow-mirror"])
    assert score.record(p, models, calibration=cuts) == (analysis, packed)
    with pytest.raises(ValueError):
        score.record(p, dict(models, extra=models["flow"]))
    with pytest.raises(ValueError):
        score.infer(None, None, None, None, "no_wheels")


def test_false_confidence_cannot_clear_missing_measurements_or_geometry():
    p, models = panel()
    gate = p.references()[1].probability
    cuts = screening.calibrate(models, gate, p.support, p.actual, p.hit)
    p.raw["support"][:4] = False
    m = replace(models["original"], probability=np.zeros_like(gate))
    report, trace, rows = c.endpoints(
        {"flow": m}, gate, p.support, p.actual, p.hit, cuts
    )
    choice = report["flow"]["decisions"]["primary"]
    assert choice["holds"] == 4 and choice["strikes"] == 0
    assert (trace["flow.selected"][:4] == -1).all()
    assert not (trace["flow.allow"] & p.hit).any()
    assert rows["flow"]["held"].sum() == 4
    assert len(rows["flow"]["brier"]) == len(p.data)


def test_reject_changed_cutoffs_and_unnecessary_hold(tmp_path):
    p, models = panel()
    gate = p.references()[1].probability
    cuts = screening.calibrate(models, gate, p.support, p.actual, p.hit)
    raw = canonical(
        dict(version="augmented-thresholds-1", selection="one", thresholds=cuts)
    )
    path = tmp_path / "test.json"
    corpus.write_once(path, raw, False)
    assert score.read_cutoffs(path, digest(raw), "one")["thresholds"] == cuts
    for h, key in [(digest(raw), "two"), ("d" * 64, "one")]:
        with pytest.raises(ValueError):
            score.read_cutoffs(path, h, key)
    ok = dict(useful=dict(lo=0.01), strike=dict(delta=0), held=dict(delta=-0.01))
    assert c.better(ok)
    for key in ("held", "strike"):
        assert not c.better(dict(ok, **{key: dict(delta=0.0001)}))
    assert not c.better(dict(ok, useful=dict(lo=0)))
