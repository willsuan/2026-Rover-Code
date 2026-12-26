"""Tests of selection, fresh calibration, paired comparisons and archived decisions."""

import numpy as np
import pytest
from rover_replay.records import canonical, digest
from . import assessment as a
from . import evaluation as e
from . import forecast, screening as s, study
from .test_assessment import fake, table_pair


def fixture(n=127):
    pred = fake(n)
    truth = pred.state.copy()
    truth[..., 0] = 1.2
    truth[..., 1:] = 0
    hit = np.zeros((n, 7), bool)
    hit[:, 0] = True
    support = ~np.zeros_like(hit)
    support[:, 6] = False
    geo = pred.probability[:, ::-1].copy()
    nets = {"sadl": pred, "paired": a.Forecast(truth, pred.probability * 0.5)}
    table = s.calibrate(nets, geo, support, truth, hit)
    return nets, geo, support, truth, hit, table


def test_no_score_can_increase_geometry_support_or_admit_blank():
    nets, geo, support, truth, hit, table = fixture()
    prob = nets["sadl"].probability
    table["geometry"]["1"]["value"] = 0.45
    table["models"]["sadl"]["levels"]["1"]["value"] = 0.7
    m = s.masks(nets["sadl"], geo, support, table, "sadl", 1)
    np.testing.assert_array_equal(m["guarded"], support & (prob < 0.7) & (geo < 0.45))
    report, trace, _ = s.evaluate(nets, geo, support, truth, hit, table)
    for method in ("endpoint", "direct", "latent"):
        chosen = trace["sadl.guarded1." + method]
        assert (chosen[~m["guarded"].any(1)] == -1).all()
        assert (chosen != 6).all()
    assert (
        report["models"]["sadl"]["choices"]["guarded1"]["endpoint"]["admissions"]
        == m["guarded"].sum()
    )
    for gate in s.masks(nets["sadl"], geo, support & False, table, "sadl", 1).values():
        assert not gate.any()
    table["geometry"]["1"]["percent"] = 5
    with pytest.raises(ValueError):
        s.masks(nets["sadl"], geo, support, table, "sadl", 1)


def test_joint_bootstrap_equals_resampling_by_start_and_preserves_failures():
    nets, geo, support, truth, hit, table = fixture()
    table["geometry"]["1"]["value"] = 0.8
    table["models"]["sadl"]["levels"]["1"]["value"] = 0.5
    table["models"]["paired"]["levels"]["1"]["value"] = 0.4
    _, _, events = s.evaluate(nets, geo, support, truth, hit, table)
    b = s.bootstrap(events, draws=157)
    for pair in s.comparisons(events):
        key = " vs ".join(".".join(k) for k in pair)
        assert b[key] == a.paired(*(events[k] for k in pair), draws=157)
    primary = s.primary(b)
    assert not primary["passes"]
    values = b[primary["key"]]
    values["useful"]["lo"] = 0.01
    values["held"]["delta"] = 0
    values["strike"]["delta"] = 1 / 127
    assert not s.primary(b)["passes"]
    values["strike"]["delta"] = 0
    assert s.primary(b)["passes"]
    values["held"]["delta"] = 0.01
    assert not s.primary(b)["passes"]


def test_pin_both_locks_and_reject_edited_inventory(tmp_path):
    keys = {}
    for group, scope in study.SUITES.items():
        methods = {name: "fit" for k in scope for name in study.GROUPS[k]}
        body = canonical(
            dict(version="action-lock-1", models=methods, dev=methods, full=True)
        )
        path = tmp_path / (group + ".json")
        path.write_bytes(body)
        keys[group] = digest(body)
    both = e.Selection.read(tmp_path, **keys)
    assert set(both.identities) == set(study.fit.VARIANTS)
    path = tmp_path / "video.json"
    path.write_bytes((tmp_path / "primary.json").read_bytes())
    with pytest.raises(ValueError):
        e.Selection.read(tmp_path, **keys)
    with pytest.raises(ValueError):
        e.Selection.read(tmp_path, keys["primary"], keys["primary"])


def test_immutable_thresholds_and_choices_are_bound_to_predictions(
    tmp_path, monkeypatch
):
    n = 26
    nets, geo, support, _, _, _ = fixture(n)
    _, d = table_pair(n)
    p = forecast.Panel(
        dict(
            support=support,
            link=geo * 2,
            risk=geo,
            rigid=np.zeros((n, 7, 20, 3)),
            adaptive=np.zeros((n, 7, 20, 3)),
        ),
        d,
    )

    def fake_infer(root, folder, selected, part, fault, video):
        d.hashes["source"] = part
        return p, nets, geo, {}

    monkeypatch.setattr(e, "infer", fake_infer)
    lock = e.Selection({}, "lock")
    h = e.calibrate(None, None, lock, tmp_path)
    assert e.calibrate(None, None, lock, tmp_path, verify=True) == h
    t = tmp_path / "thresholds.json"
    table = e.thresholds(t, lock, h)
    k = e.assess(None, None, lock, table, h, tmp_path, "test")
    assert e.assess(None, None, lock, table, h, tmp_path, "test", verify=True) == k
    assert digest((tmp_path / "summary.json").read_bytes()) == k
    table["clean"]["source"]["source"] = "test"
    with pytest.raises(ValueError):
        e.assess(None, None, lock, table, h, tmp_path, "test")
    with pytest.raises(ValueError):
        e.thresholds(t, e.Selection({}, "swapped"), h)
    t.write_bytes(t.read_bytes() + b" ")
    with pytest.raises(ValueError):
        e.thresholds(t, lock, h)
