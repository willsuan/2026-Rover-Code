"""Uncertainty uses the available prefix and one calibration unit per drive."""

from dataclasses import replace

import numpy as np
import pytest

from . import fusion as F, online, radius as R, uncertainty as U
from .test_fusion import fixture, raw, learned


def scale():
    rng = np.random.default_rng(189)
    w = {k: rng.normal(0, 0.1, size=v) for k, v in R.layout().items()}
    w["scale"].fill(0.2)
    w["elapsed"].fill(0.02)
    return R.Scale(w)


def test_radii_match_each_stream_step_even_in_gaps():
    a, z = fixture()
    reader = learned(F.Recipe("residual"))
    x = raw(a, z)
    y, gates = reader.evaluate(x)
    values = R.sequence(x, y, gates)
    assert values[0, :, R.FIELDS.index("age")].tolist() == [
        1,
        0,
        1,
        0,
        1,
        2,
        3,
        0,
        1,
        0,
        1,
        0,
        1,
        2,
    ]
    model = scale()
    predicted = model.predict(values)["recurrent"]
    monitor = R.Stream(model, 1.5)
    stream = online.Filter(reader, True)
    result = [
        monitor.update(stream.step(u, v), u, v) for u, v in zip(a, z, strict=True)
    ]
    np.testing.assert_allclose(result, 1.5 * predicted[0], atol=1e-13, rtol=0)
    x["body"][:, 7:] += 1.2
    x["truth"] = np.ones_like(y) * 999  # ignored by all causal feature paths
    values2 = R.sequence(x, *reader.evaluate(x))
    np.testing.assert_array_equal(values2[:, :7], values[:, :7])
    np.testing.assert_array_equal(
        model.predict(values2)["recurrent"][:, :7], predicted[:, :7]
    )
    with pytest.raises(ValueError, match="misaligned"):
        monitor.update(stream_result(a, z), a[0], z[0])
    with pytest.raises(ValueError, match="aborted"):
        monitor.update(None, None, None)


def stream_result(a, z):
    return online.Filter(learned(F.Recipe("instant")), True).step(a[0], z[0])


def test_uncertainty_checks_sensor_identity():
    a, z = fixture()
    reading = stream_result(a, z)
    meter = R.Stream(scale(), 1.0)
    with pytest.raises(ValueError, match="misaligned"):
        meter.update(replace(reading, prior=reading.prior + 0.5), a[0], z[0])


def test_numeric_export_is_bound_to_shape_and_protocol():
    obj = scale()
    data = R.encode(obj)
    model = R.decode(data, R.digest(data))
    assert R.encode(model) == data
    with pytest.raises(ValueError):
        model.weights["center"][0] = 0.0
    with pytest.raises(ValueError):
        R.decode(data + b" ", R.digest(data + b" "))
    with pytest.raises(ValueError):
        R.decode(data, "wrong")
    with pytest.raises(ValueError):
        R.Scale(dict(obj.weights, elapsed=np.zeros(R.STEPS)))
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, R.STEPS + 1, len(R.FIELDS))))
    with pytest.raises(ValueError):
        R.Stream(obj, float("nan"))


def test_simultaneous_calibration_counts_one_maximum_per_drive():
    # 40 drives give rank 39. Two very poor views of a single physical
    # drive are still one extreme value. The next worst is a mid-run spike.
    e = np.ones((80, R.STEPS))
    e[0:2] = 99
    e[3, 19] = 4
    s = {k: np.full_like(e, i) for i, k in enumerate(R.METHODS, 1)}
    groups = {"matched": np.arange(80).reshape(-1, 2)}
    factors, rows = U.calibrate(groups, e, s)
    assert factors == {"fixed": 4, "elapsed": 2, "recurrent": 4 / 3}
    assert rows["fixed"]["matched"] == {"n": 40, "rank": 39, "bound": 4.0}
    with pytest.raises(ValueError, match="pairing"):
        U.calibrate({"a": np.array([[2, 2]])}, e, s)
    s["fixed"][0, 5] = np.nan
    with pytest.raises(ValueError, match="scale"):
        U.calibrate(groups, e, s)
