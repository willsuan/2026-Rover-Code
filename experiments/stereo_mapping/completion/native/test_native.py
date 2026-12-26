"""Check the optional native filter independently of the measured benchmarks."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from ...cpu.predict import Reference
from ...test_filter import models
from ...test_geometry import plane
from .. import bank, compare, mixture
from . import Native, benchmark


def numerical():
    rng = np.random.default_rng(481)
    width = mixture.WIDTH
    inputs = len(bank.COLUMNS)

    def weight(*dims):
        return (rng.normal(size=dims) * 0.32).astype(np.float32)

    return mixture.Model(
        "adaptive",
        dict(
            center=weight(inputs),
            spread=1 + np.abs(weight(inputs)),
            w1=weight(inputs, width),
            b1=weight(width),
            w2=weight(width, width),
            b2=weight(width),
            w3=weight(width, mixture.OUTPUTS),
            b3=weight(mixture.OUTPUTS),
        ),
    )


def test_matching_adaptive_filter_and_rejected_inputs():
    pytest.importorskip("_completion_cpu")
    reference = numerical()
    local = Native(reference)
    rng = np.random.default_rng(32)
    for n in (1, 29, 1024, 13713, 40301):
        data = rng.normal(size=(n, len(bank.COLUMNS))).astype(np.float32)
        data[:, : bank.N] = rng.uniform(0, 255, (n, bank.N))
        data[:, bank.N : 2 * bank.N] = rng.integers(0, 2, (n, bank.N))
        data[:, bank.N] = 1
        a, b = reference.predict(data), local.predict(data)
        np.testing.assert_array_equal(a.intensity, b.intensity)
        np.testing.assert_array_equal(a.scale, b.scale)
    with pytest.raises(ValueError, match="shape"):
        local.predict(np.zeros((10, 17), np.float32))
    with pytest.raises(TypeError):
        local.predict(data.astype(np.float64))
    with pytest.raises(TypeError):
        local.predict(data[::2])
    data[-1, bank.N] = 0
    with pytest.raises(ValueError, match="unavailable"):
        local.predict(data)
    data[0, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        local.predict(data)


def test_replay_order_and_reference_against_the_numerical_comparison():
    pytest.importorskip("_completion_cpu")
    reference = numerical()
    local = Native(reference)
    global_model = mixture.Model(
        "global", dict(logits=np.zeros(mixture.OUTPUTS, np.float32))
    )
    bundle = {"global": global_model, "adaptive": reference}
    base = Reference(models()["temporal"])
    stream = [(i, i * 1000, plane(i)) for i in range(7)]
    expected, _ = compare.replay(stream, [(0, 6)], base, bundle)
    engines = dict(reference=reference, native=local)
    rows, times = benchmark.replay(stream, expected, base, engines)
    assert [r["first"] for r in times[:4]] == [
        "reference",
        "native",
        "native",
        "reference",
    ]
    status = Counter(r["status"] for r in rows)
    checked = benchmark.summarize(rows, times)
    assert status["ok"] == checked["accepted"]
    assert 0 < checked["completed"] < checked["pixels"]
    with pytest.raises(ValueError, match="incomplete"):
        benchmark.replay(stream[:-1], expected, base, engines)


def test_float_parity_and_runtime_decisions():
    a = np.ones((2, 3), np.float32)
    x = np.ones(2, np.float32)
    benchmark.compare_outputs(dict(reference=(a, x), native=(a.copy(), x.copy())))
    with pytest.raises(ValueError, match="roundoff"):
        benchmark.compare_outputs(
            dict(reference=(a, x), native=(a, np.nextafter(x, np.float32(2))))
        )
    rows = [dict(index=0, status="ok", completed=13, pixels=15)]
    shared = dict(cpu_ms=6, wall_ms=8)
    measured = dict(reference=shared, native=dict(cpu_ms=4, wall_ms=10))
    times = [dict(index=0, **benchmark.totals(shared, shared, measured))]
    assert benchmark.summarize(rows, times)["prefer_native"]
    measured["native"]["cpu_ms"] = 5
    times = [dict(index=0, **benchmark.totals(shared, shared, measured))]
    assert not benchmark.summarize(rows, times)["prefer_native"]
    with pytest.raises(ValueError, match="unpaired"):
        benchmark.summarize(rows, [])
