"""Method identity, calibration isolation, paired resampling and immutable outputs."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from . import forecast as F, evaluate as E, data as D, reader as R, kernel as K
from .test_dynamics import sample, fitted


def study():
    p = sample()
    model = fitted(p)
    rng = np.random.default_rng(12)
    nets = {
        kind: [
            R.Network(
                model,
                kind,
                {
                    k: rng.normal(0, 0.05, shape).astype("f4")
                    for k, shape in R.shape().items()
                },
            )
            for _ in R.SEEDS
        ]
        for kind in R.KINDS
    }
    return F.Source.build(p, model, K.GRID[0], nets)


def test_forecast_and_averaging():
    s = study()
    q = sample().request
    assert F.causal(s, {}, q) == 60
    a = s.predict(q)
    assert set(a) == set(F.names("same"))
    for k in F.METHODS:
        np.testing.assert_array_equal(a[k], s.one(k, q))
    with pytest.raises(ValueError):
        F.names("fit")
    with pytest.raises(ValueError):
        s.one("other", q)


def test_nested_support_prefix_excludes_later_labels_and_blind_inputs():
    s = study()
    p = sample("support", count=24)
    # A nonzero calibration residual also exercises the ideal baseline.
    p = replace(p, target=p.target + np.array([0.02, -0.01, 0.005]))
    a = F.corrections(s, p)
    y = p.target.copy()
    y[4 * D.ROWS :, :, 0] += 1
    b = F.corrections(s, replace(p, target=y))
    c = F.corrections(s, replace(p, request=p.request.blind()))
    for k in F.METHODS:
        name = k + "+4"
        np.testing.assert_array_equal(
            a[name].kernel.coefficients, b[name].kernel.coefficients
        )
        name = k + "+12"
        assert not np.array_equal(
            a[name].kernel.coefficients, b[name].kernel.coefficients
        )
        assert np.array_equal(
            a[name].kernel.coefficients, c[name].kernel.coefficients
        ) == (k == "blind")
    q = sample("shift").request
    assert F.causal(s, a, q) == 132
    assert set(F.predict(s, a, q)) == set(F.names("shift"))
    with pytest.raises(ValueError):
        F.corrections(s, replace(p, split="shift"))


def test_grouped_resampling_and_equal_platform_weights():
    rng = np.random.default_rng(81)
    assert np.all(E.weights(8, rng) == 1 / 8)
    np.testing.assert_allclose(E.weights(19, rng).sum(1), 1)
    with pytest.raises(ValueError):
        E.weights(7, rng)
    table = {}
    for n, k in enumerate(D.ROBOTS):
        labels = F.names("shift")
        m = np.repeat(rng.uniform(0.1, 0.2, (10 + 21 * n, 1)), len(labels), axis=1)
        m[:, labels.index("residual")] += n * 0.10
        table[k] = m
    c = E.paired(table, "shift")["contrasts"]["residual vs identified"]
    assert c["delta"] == pytest.approx(0.1)
    np.testing.assert_allclose(c["interval"], 0.1, atol=1.0e-12)
    with pytest.raises(ValueError):
        E.paired({}, "shift")


def test_replay_pins_partitions_and_bytes(tmp_path):
    doc = F.metadata("husky", "dev", {"reader": "test"})
    preds = {k: np.zeros(doc["shape"][1:]) for k in doc["methods"]}
    key = F.store(tmp_path, doc, preds, False)
    assert F.store(tmp_path, doc, preds, True) == key
    paths, observed = E.read(tmp_path, doc)
    assert key == observed and set(paths) == set(preds)
    with pytest.raises(ValueError):
        E.read(tmp_path, dict(doc, readers={"reader": "changed"}))
    with pytest.raises(ValueError):
        F.store(tmp_path, doc, {}, True)
    file = tmp_path / "husky" / "dev.bin"
    body = file.read_bytes()
    file.write_bytes(b"x" + body[1:])
    with pytest.raises(ValueError):
        E.read(tmp_path, doc)
    with pytest.raises(ValueError):
        F.store(tmp_path, doc, preds, True)
    file.write_bytes(body[1:])
    with pytest.raises(ValueError):
        E.read(tmp_path, doc)
