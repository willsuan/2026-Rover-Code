from types import SimpleNamespace
import numpy as np
import pytest

from . import dataset, measure, pad, study
from .. import corpus


def exercise(n=96, part="dev", fault="same"):
    rng = np.random.default_rng(392)
    base = rng.uniform(-0.05, 0.05, (n, 7, 4, 5))
    guard = dict(
        strip=rng.random((n, 7)),
        support=rng.random((n, 7)) > 0.2,
        rigid=rng.random((n, 7)),
        risk=rng.random((n, 7)),
    )
    return dataset.Dataset(
        np.zeros((n, 5, 7, 4, 23)),
        base,
        base + 0.03,
        rng.random((n, 7)) > 0.95,
        rng.random(n) > 0.4,
        guard,
        "stub",
        "stub",
        part,
        fault,
    ).check()


def test_correction_cannot_restore_rejected_requests():
    d = exercise()
    pred = {k: d.forecast() for k in measure.NAMES}
    result, events, _ = measure.report(d, pred, d.guards["support"], None)
    assert result["paired"]["all"]["task-empty"]["endpoint_m"]["hi"] == 0
    for e in events.values():
        np.testing.assert_array_equal(e, events["original"])
    with pytest.raises(ValueError):
        measure.report(d, pred, np.ones_like(d.hit), None)
    pred["turn"] = type(pred["turn"])(d.base, d.guards["risk"] * 0.999)
    with pytest.raises(ValueError):
        measure.report(d, pred, d.guards["support"], None)


def test_motion_effect_and_uncertainty_share_the_same_population():
    c = exercise(corpus.COUNTS["calibration"], "calibration")
    level = measure.calibration(c, {k: c.forecast() for k in measure.NAMES})
    v = exercise(part="test")
    models = {k: v.forecast() for k in measure.NAMES}
    models["task"] = v.forecast(v.actual)
    report, events, _ = measure.report(v, models, v.guards["support"], level)
    assert report["paired"]["rest"]["task-original"]["endpoint_m"]["hi"] < -0.04
    assert report["models"]["task"]["uncertainty"]["fraction"] == 1
    np.testing.assert_array_equal(events["task"] < 0, events["original"] < 0)
    with pytest.raises(ValueError):
        measure.calibration(v, models)


def test_shards_resampled_with_actual_subgroup_counts():
    n = 32 * 3
    take = np.arange(n) % 2 == 0
    take[:31] = True
    z = np.zeros(n)
    rows = {k: {"metric": z} for k in measure.NAMES}
    rows["task"] = {"metric": np.repeat([1.0, 3.0, 5.0], 32)}
    result = measure.compare(rows, take, block=True)
    d = result["task-empty"]["metric"]
    assert d["delta"] == np.mean(rows["task"]["metric"][take])
    assert d["lo"] == 1.0 and d["hi"] == 5.0
    with pytest.raises(ValueError):
        measure.compare(rows, take[1:], block=True)
    with pytest.raises(ValueError):
        measure.compare(rows, ~np.ones(n, bool))


def test_nontrivial_pad_loads_are_retained_by_profile():
    data = np.zeros((7, 4, len(pad.COLUMNS)))
    data[5, 2, pad.COLUMNS.index("contact_peak_n")] = 2
    data[2, 1, pad.COLUMNS.index("low_load_ticks")] = 20
    result = measure.mechanical(data)
    assert result["entropy"]["strikes"] == 1 and result["task"]["strikes"] == 0
    assert result["turn"]["low_load_starts"] == 1


def test_phase_arguments_cannot_skip_the_development_decision(tmp_path):
    with pytest.raises(ValueError):
        study.execute(SimpleNamespace(panel="old", thresholds=None), verify=False)
    with pytest.raises(ValueError):
        study.execute(
            SimpleNamespace(panel="dev", thresholds="not-ready"), verify=False
        )
    source = tmp_path / "input.npz"
    source.write_bytes(corpus.encode({"new": np.arange(8)}))
    with pytest.raises(ValueError):
        study.verified_arrays(
            tmp_path, {"files": {"input.npz": "changed"}}, "input.npz", ["new"]
        )
