"""Closed-form, malformed-input and PyTorch comparisons on invented trajectories."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import numpy as np
import pytest

from rover_replay.records import digest
from .. import network, predict, train
from ..test_motion import data
from . import check, export, measure, runtime


@pytest.fixture(scope="module")
def setup():
    backend = pytest.importorskip("_recorded_motion")
    train.setup(35542)
    panel = data()
    fit = train.readers(train.anchors(panel))
    models = {
        k: [network.Predictor(network.DESIGNS[k]).eval() for _ in range(3)]
        for k in runtime.KINDS
    }
    return backend, predict.Roster(*fit, models, {}), panel.request


@pytest.fixture
def reader(setup):
    native, roster, q = setup
    params = export.extract(roster, "teacher")
    return runtime.Reader("teacher", native.Rational(*params, True)), check.menu(
        q, 3, 12, "branch"
    )


@pytest.mark.parametrize("name", runtime.KINDS)
@pytest.mark.parametrize("kind", check.MATH)
@pytest.mark.parametrize("style", check.MENUS)
def test_synthetic_parity_and_export(setup, tmp_path, name, kind, style):
    _, roster, q = setup
    export_data = export.package(*export.extract(roster, name), name, "aa" * 32)
    model = tmp_path / "numeric.npz"
    model.write_bytes(export_data)
    reader = runtime.load(model, digest(export_data), "aa" * 32, name, math=kind)
    requests = check.menu(q, 3, 21, style)
    result = check.evaluate(
        reader, requests, check.reference(roster, requests, name), multiple=True
    )
    assert result["ticks"] == 420
    if style == "branch":
        assert result["distinct"] == 5 + 4 * 5 + 21 * 10
    if style == "unique":
        assert result["distinct"] == 420
    for invalid in (b"", export_data + b" "):
        with pytest.raises(ValueError):
            runtime.unpack(invalid, digest(export_data), "aa" * 32, name)
    with pytest.raises(ValueError, match="selection"):
        runtime.unpack(export_data, digest(export_data), "cc" * 32, name)
    other = next(o for o in runtime.KINDS if o != name)
    with pytest.raises(ValueError, match="changed"):
        runtime.unpack(export_data, digest(export_data), "aa" * 32, other)


def test_smaller_torch_path_is_equivalent(setup):
    _, roster, q = setup
    x = check.menu(q, 0, 10, "recorded")
    pose, sd, _ = roster.learned(x, "teacher", False)
    curve, s = measure.reduced(roster, x)
    np.testing.assert_allclose(curve, pose, rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(s, sd, rtol=0, atol=1.0e-6)


def test_every_prefix_and_permutation(reader):
    engine, q = reader
    h = q.history[0]
    full = engine(h, q.control)
    for t in range(1, 21):
        view = np.ascontiguousarray(q.control[::-1, :t])
        a = engine(h, view)
        np.testing.assert_array_equal(a.pose, full.pose[::-1, :t])
        np.testing.assert_array_equal(a.spread, full.spread[::-1, :t])
        np.testing.assert_array_equal(a.prior, full.prior[::-1, :t])


def test_no_implicit_approximate_merge_or_accidental_suffix_reuse(reader):
    engine, q = reader
    h = q.history[0]
    u = q.control[:4].copy()
    u[:] = u[0]
    u[1, 0, 0] = np.nextafter(u[0, 0, 0], 1.0e3)
    u[2, 17, 0] -= 0.02
    u[3, 17] = u[2, 17]
    a = check.compare(engine, h, u)
    assert a.updates == 43
    assert np.array_equal(a.pose[2], a.pose[3])


def test_no_dead_reckoning_when_odometry_is_disabled(setup):
    native, roster, q = setup
    params = export.extract(roster, "inertial")
    engine = runtime.Reader("inertial", native.Rational(*params, False))
    changed = q.history[0].copy()
    changed[:, 2:5] += 1.0
    np.testing.assert_array_equal(
        engine(q.history[0], q.control).pose, engine(changed, q.control).pose
    )


def test_no_alias_or_cross_query_state(setup):
    native, roster, q = setup
    plant, nets = deepcopy(export.extract(roster, "teacher"))
    engine = runtime.Reader("teacher", native.Standard(plant, nets, True))
    expected = engine(q.history[0], q.control)
    plant["plant"][:] = 0
    nets[1]["rate.2.bias"][:] = 5.0
    np.testing.assert_array_equal(engine(q.history[0], q.control).pose, expected.pose)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = pool.map(lambda i: engine(q.history[i], q.control), range(8))
    for i, result in enumerate(results):
        np.testing.assert_array_equal(engine(q.history[i], q.control).pose, result.pose)


def test_admission_checks_arrays_and_clocks_separately(reader):
    engine, q = reader
    h = q.history[0]
    for x in (
        np.zeros((129, 20, 2)),
        np.zeros((1, 0, 2)),
        np.zeros((1, 21, 2)),
        np.zeros(2),
        q.control.astype(np.float32),
        q.control[::-1],
        q.control.tolist(),
        q.control * 0 + np.nan,
        q.control * 0 + 11.0,
        np.zeros((2, 12, 1)),
    ):
        with pytest.raises(ValueError):
            engine(h, x)
    for obs in (
        np.zeros((10, 9)),
        np.zeros((9, 8)),
        h[::-1],
        h + np.inf,
        h.astype(np.float32),
    ):
        with pytest.raises(ValueError):
            engine(obs, q.control)
    with pytest.raises(ValueError):
        engine(h, q.control, share=1)
    poses = engine(h, np.zeros((128, 1, 2)))
    assert poses.updates == 1


def test_wrong_plan_does_not_pass_as_shared(setup, reader):
    _, roster, req = setup
    engine, _ = reader
    with pytest.raises(ValueError, match="histories"):
        check.evaluate(
            engine, req, check.reference(roster, req, "teacher"), multiple=True
        )


def test_reject_malformed_models(setup):
    native, roster, _ = setup
    fit, nets = deepcopy(export.extract(roster, "teacher"))
    for patch in (
        {"lag": np.zeros(3, dtype=np.int64)},
        {"plant": fit["plant"].T.copy()},
        {"persistence": np.array([1.0, 1.0, 0.0])},
        {"bank": fit["bank"] * np.nan},
    ):
        with pytest.raises(ValueError):
            native.Standard({**fit, **patch}, nets, True)
    with pytest.raises(ValueError):
        native.Standard(fit, nets[:2], True)
    nets[0]["start.0.bias"] = np.ones(1, np.float32)
    with pytest.raises(ValueError):
        native.Standard(fit, nets, True)
