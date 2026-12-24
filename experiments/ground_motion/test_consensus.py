"""Tile weighting, training isolation and uncertainty refusal."""

import cv2
import numpy as np
import pytest
from . import consensus as C, consensus_run as D, rig_check as X


def test_eliminating_local_offsets():
    rng = np.random.default_rng(870)
    idx = X.grid()[3]
    J = rng.normal(size=(len(idx), 6))
    e = J[:, 2] * 2.1 + J[:, 3] * 0.2
    w = rng.uniform(0.1, 1.0, size=len(idx))
    a = C.tile_system(J, e, w)
    b = C.tile_system(J, e + rng.uniform(-1.0, 1.0, 91)[idx], w)
    assert all(np.max(abs(m - n)) < 1e-6 for m, n in zip(a, b))
    assert np.max(abs(a[3] - 2.1 * a[0] - 0.2 * a[1])) < 1e-8
    assert np.max(abs(a[4] - 2.1 * a[1] - 0.2 * a[2])) < 1e-8


def test_metric_trims_large_residuals_and_handles_missing():
    def reading(x):
        return X.Result((0.0, 14.0, 8.0 + x), (0.0, 14.0, 8.0), abs(x), 0.0, abs(x), "")

    bad = X.Result(None, (0.0, 14.0, 8.0), None, None, None, "missing")
    samples = [reading(v) for v in np.linspace(-0.09, 0.09, 100)]
    with pytest.raises(ValueError):
        C.Metric.fit([bad] * 100)
    fitted = C.Metric.fit([*samples, reading(20.0), bad])
    assert abs(fitted.location[2]) < 0.005
    assert fitted.score(bad) is None
    assert fitted.score(reading(0.01)) < fitted.score(reading(0.6))
    assert not fitted.location.flags.writeable
    with pytest.raises(ValueError):
        C.Metric(np.zeros(4), np.ones((4, 4)))
    with pytest.raises(ValueError):
        C.Metric(np.full(4, np.nan), np.eye(4))


def test_distinct_evidence_and_cases():
    stages = [*D.STAGES]
    assert len(set().union(*(D.indices(s) for s in stages))) == 3 * D.first.COUNT
    assert min(D.indices("calibration")) > 2 * D.first.COUNT
    cv2.setNumThreads(1)
    a = [D.sample(17322, "fit")]
    b = [D.sample(17323, "calibration")]
    D.distinct(a, b)
    assert all(
        set(v) == {"source", "measurements"}
        for table in (a, b)
        for v in table[0]["views"].values()
    )
    with pytest.raises(ValueError):
        D.distinct(a, b, a)
    with pytest.raises(ValueError):
        D.report(None, None, b)


def test_same_votes_used_in_either_metric():
    cv2.setNumThreads(1)
    test = [D.sample(17200, "test")]
    fit = C.Metric(np.zeros(4), np.eye(4))
    limits = {k: dict(limit_px=0.25) for k in D.METHODS}
    result = D.report(fit, limits, test)
    for case in result["cases"].values():
        assert case["whitened"]["unknown"] == case["vote"]["unknown"]
        assert sum(case["vote"][v] for v in ("consistent", "warning", "unknown")) == 1
    assert result["cases"]["blank/normal"]["vote"]["unknown"] == 1


def test_view_order_survives_json_roundtrip():
    readings = []
    rng = np.random.default_rng(454)
    for i in range(64):
        views = {}
        for tag in D.first.SURFACE:
            x = rng.normal(0, 0.1, 4)
            z = X.Result(
                tuple(x[:3]),
                (0.0, 0.0, 0.0),
                float(np.linalg.norm(x[:3])),
                float(x[3]),
                float(np.linalg.norm(x)),
                "",
            )
            views[tag + "/normal"] = dict(measurements={"vote": D.asdict(z)})
        readings.append(dict(index=i, views=views))
    decoded = D.parse(D.canonical(readings))
    assert list(readings[0]["views"]) != list(decoded[0]["views"])
    assert D.fit(readings).data() == D.fit(decoded).data()
