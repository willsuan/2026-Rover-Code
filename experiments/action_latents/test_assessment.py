"""Paired action evidence and the screen can be tested without a renderer."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from rover_replay.records import canonical, digest
from . import assessment as a
from . import forecast, fit, table
from .test_forecast import data, labels


def fake(n=100):
    rng = np.random.default_rng(422)
    p = np.arange(n * 7, dtype=float).reshape(n, 7) / (n * 7)
    state = rng.normal(size=(n, 7, 4, 5))
    return a.Forecast(state, p, np.full((n, 5, 7), 1 / 7), rng.random((n, 5, 7))).check(
        n
    )


def test_forecast_rejects_nonfinite_probability_invalid_modes_and_extraneous_axes():
    p = fake()
    for change in [
        dict(probability=p.probability + 1),
        dict(state=p.state[:, 0]),
        dict(scale=np.zeros_like(p.state[..., 0])),
        dict(policy=p.policy + 0.01),
        dict(search=p.search[:, :, 0]),
        dict(state=p.state * np.nan),
        dict(state=p.state.astype(int)),
    ]:
        with pytest.raises(ValueError):
            replace(p, **change).check(len(p.state))
    with pytest.raises(ValueError):
        a.ensemble([p])
    with pytest.raises(ValueError):
        a.ensemble([p, replace(p, policy=None)])


def test_calibration_ties_missing_support_and_rank_zero():
    p = fake()
    target = p.state.copy()
    support = np.ones_like(p.probability, dtype=bool)
    hit = np.zeros_like(support)
    hit[:, 1:4] = True
    support[0, :3] = False
    # Rank 1 of 100 starts with contact. The first supported positive is slot 3.
    levels = a.calibrate(p, support, target, hit)["levels"]
    assert levels["1"]["value"] == p.probability[0, 3]
    assert levels["5"]["value"] == p.probability[4, 1]
    assert not a.admit(p.probability, support, levels["1"]).any()
    tied = replace(p, probability=np.full_like(p.probability, 0.2))
    t = a.calibrate(tied, support, target, hit)["levels"]["1"]
    assert not a.admit(tied.probability, support, t).any()
    hit[88:] = False
    t = a.calibrate(p, support, target, hit)["levels"]["1"]
    assert t["value"] == 0 and t["rank"] == 0


def test_uncertainty_uses_all_siblings_and_all_times_not_marginal_points():
    p = fake(19)
    actual = p.state.copy()
    actual[:, 5, 0, 0] += np.arange(19)
    level = a.radius_level(p, actual)
    assert level == dict(n=19, rank=18, q=17, relative=False)
    report, radius = a.intervals(p, actual, level)
    assert report["covered_starts"] == 18
    assert report["point_coverage"] == pytest.approx(1 - 1 / (19 * 7 * 4))
    assert np.all(radius == 17)
    q = replace(p, state=p.state + 0.2)
    m = a.ensemble([p, q])
    np.testing.assert_allclose(m.scale, 0.02 + 0.1 * np.sqrt(2))
    with pytest.raises(ValueError):
        a.intervals(m, actual, level)
    with pytest.raises(ValueError):
        a.intervals(p, actual, dict(level, q=-1))
    with pytest.raises(ValueError):
        a.radius_level(fake(8), actual[:8])
    with pytest.raises(ValueError):
        a.radius_level(p, actual[:1])


def test_tie_aware_retrieval_and_within_start_concordance():
    z = np.broadcast_to(np.arange(7)[None, :, None, None], (6, 7, 4, 2))
    assert a.retrieval(z, z)["top1"] == 1
    assert a.retrieval(np.roll(z, 1, axis=1), z)["top1"] == 0
    assert a.retrieval(z * 0, z * 0)["top1"] == pytest.approx(1 / 7)
    hit = np.zeros((6, 7), dtype=bool)
    hit[0] = True
    hit[1:, 0] = True
    assert a.concordance(hit.astype(float), hit) == dict(starts=5, mean=1.0)
    assert a.concordance(np.ones_like(hit, dtype=float), hit)["mean"] == 0.5
    assert a.concordance(1.0 - hit, hit)["mean"] == 0
    assert a.concordance(1.0 - hit, ~hit | hit)["mean"] is None


def test_held_is_no_selection_and_has_no_leak_or_forgiven_success():
    p = fake(4)
    actual = p.state * 0
    actual[..., 0] = 1.2
    hit = p.probability < 0
    hit[0, 6] = True
    hit[1, :] = True
    hit[3, 2] = True
    mask = ~hit
    mask[0] = False
    mask[3, 2] = True
    mask[3, 3] = False
    r, b = a.choices(p.search * 0, mask, actual, hit)
    assert (b["selected"][:, 0] == [-1, -1, 3, 2]).all()
    assert (b["strike"][:, 0] == [0, 0, 0, 1]).all()
    assert (b["useful"][:, 0] == [0, 0, 1, 0]).all()
    assert r["leaks"] == 1
    first = r["primary"]
    assert first["available"] == 3 and first["holds"] == 2
    assert (
        first["unnecessary_holds"] == 1
        and first["strikes"] == 1
        and first["terminal"] == 1
    )
    assert r["offset"]["holds"] == 8
    assert r["primary"]["mean_excess_m"] == 0
    assert np.all(a.decide(p.search * 0, mask)[:, 0] == [-1, -1, 3, 2])
    with pytest.raises(ValueError):
        a.choices(p.search, mask, actual, hit[:1])


def test_bootstrap_preserves_whole_starts():
    p = fake(4)
    actual = p.state * 0
    hit = np.zeros((4, 7), dtype=bool)
    prev = a.choices(p.search, hit, actual, hit)[1]
    live = a.choices(p.search, ~hit, actual, hit)[1]
    b = a.paired(live, prev, draws=100)
    assert (
        b["useful"]
        == b["useful_offset"]
        == dict(delta=1.0, lo=1.0, hi=1.0, gain=4, loss=0)
    )
    assert b["held"]["hi"] == -1
    with pytest.raises(ValueError):
        a.paired(live, dict(prev, held=prev["held"][:1]), draws=10)


def table_pair(n):
    x = data(n)
    del x["frozen"]
    y = labels(n)
    y["stamp"] = torch.zeros((n, 7), dtype=torch.int32)
    train = table.Table(x, y, dict(source="train", observations="c"), "fit", "clean")
    dev = replace(train, part="dev", hashes=dict(source="dev", observations="d"))
    return train, dev


def test_run_roundtrip_lock_tamper_and_wrong_sensor(tmp_path, monkeypatch):
    train, dev = table_pair(10)
    p = forecast.Panel(
        dict(
            support=np.ones((10, 7), bool),
            link=np.zeros((10, 7)),
            risk=np.full((10, 7), 0.04),
            rigid=np.zeros((10, 7, 20, 3)),
            adaptive=np.zeros((10, 7, 20, 3)),
        ),
        dev,
    )
    monkeypatch.setattr(forecast, "panel", lambda *args: p)
    h, _ = fit.fit(train, dev, tmp_path, "plain", epochs=1, batch=10)
    nets, identities, _ = forecast.run_models(p, tmp_path, ["plain"])
    assert identities["plain"] == h
    source = forecast.package(p, nets)
    raw, restored = forecast.unpack(source)
    np.testing.assert_array_equal(raw["physical"], p.actual)
    np.testing.assert_array_equal(restored["plain"].state, nets["plain"].state)
    with pytest.raises(ValueError):
        forecast.run_models(
            replace(p, data=replace(dev, fault="no_wheels")), tmp_path, ["plain"]
        )
    with pytest.raises(ValueError):
        forecast.run_models(
            replace(p, data=replace(dev, hashes=dict(source="alien"))),
            tmp_path,
            ["plain"],
        )
    with pytest.raises(ValueError):
        forecast.develop(None, tmp_path, tmp_path, ["plain", "no_wheels"])
    with pytest.raises(ValueError):
        forecast.develop(None, tmp_path, tmp_path, ["frozen"])
    d = tmp_path / "dev"
    check = forecast.develop(None, tmp_path, d, ["plain"])
    assert forecast.develop(None, tmp_path, d, ["plain"], verify=True) == check
    lock = tmp_path / "locked.json"
    with pytest.raises(ValueError):
        forecast.freeze([d], tmp_path, lock)
    generated = forecast.freeze([d], tmp_path, lock, full=False)
    with pytest.raises(ValueError):
        forecast.lock(lock, generated)
    with pytest.raises(ValueError):
        forecast.freeze([d, d], tmp_path, lock, full=False)
    (d / "dev.npz").write_bytes(source + b"x")
    with pytest.raises(ValueError):
        forecast.freeze([d], tmp_path, lock, full=False)


def test_lock_rejects_substitution_and_noncanonical_bytes(tmp_path):
    path = tmp_path / "locked.json"
    body = canonical(
        dict(version="action-lock-1", models={"a": "mock"}, dev={"a": "dev"}, full=True)
    )
    path.write_bytes(body)
    assert forecast.lock(path, digest(body)) == {"a": "mock"}
    with pytest.raises(ValueError):
        forecast.lock(path, digest(b""))
    path.write_bytes(body + b" ")
    with pytest.raises(ValueError):
        forecast.lock(path, digest(path.read_bytes()))
