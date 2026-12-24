"""Check compiled and reference calculations, missing evidence and timed outputs."""

from types import SimpleNamespace
import numpy as np
import pytest

from . import runtime as R, measure, model, timing
from .test_model import save


@pytest.mark.parametrize("arm", measure.ARMS)
def test_matching_graph(tmp_path, arm):
    pytest.importorskip("onnx")
    save(tmp_path, arm)
    m = model.Model.load(tmp_path, arm)
    blob = R.converter.graph(m.net)
    assert blob == R.converter.graph(m.net)
    graph = R.Graph(m, blob)
    rng = np.random.default_rng(4825)
    for ready in (True, False):
        x = rng.uniform(-1, 1, (16, 48, 52)).astype("f4")
        observed = np.array([ready])
        ref = m.net.batch(x[None], observed)
        result = graph.forward(x, observed)
        np.testing.assert_allclose(result.risk, ref.risk, atol=2e-6)
        np.testing.assert_array_equal(result.raised, ref.raised)


def test_stereo_timing_requires_paired_support_and_decisions():
    pair = np.zeros((2, *measure.S.SHAPE), "u1")
    z = np.zeros((8, 4), bool)
    pipe = SimpleNamespace(run=lambda *a: R.Output(z, z, ""))
    rows = timing.measure_rows(pipe, [pair, pair])
    assert timing.measure_rows(pipe, [pair, pair], rows) == rows
    assert timing.stats(rows)["agreement_checked"]["fallback"] == 0
    rows[0]["ns"]["match"] = 0
    with pytest.raises(ValueError):
        timing.stats(rows)
    pipe.run = lambda k, image, mode: R.Output(z, z if k == "single" else ~z, "")
    with pytest.raises(ValueError, match="observation"):
        timing.measure_rows(pipe, [pair])
    pipe.run = lambda k, image, mode: R.Output(z if mode == "checked" else ~z, z, "")
    with pytest.raises(ValueError, match="decisions"):
        timing.measure_rows(pipe, [pair])


def test_conditional_fallback(monkeypatch):
    runner = object.__new__(R.Pipeline)
    pair = np.zeros((2, *measure.S.SHAPE), "u1")
    calls = []

    def match(a):
        assert a is pair
        calls.append(a.shape)
        return np.zeros(measure.S.SHAPE, "u2")

    monkeypatch.setattr(R.measure, "disparity", match)
    grid = SimpleNamespace(field=np.full((2, 48, 52), 0.4), reason="")
    monkeypatch.setattr(R.project, "patch", lambda a: SimpleNamespace(preview=grid))
    runner.native = SimpleNamespace(patch=lambda a, rays: SimpleNamespace(preview=grid))
    runner.models = {"agreement": SimpleNamespace(net=SimpleNamespace(threshold=70))}

    def fake(arm, pair, p, fast):
        rank = np.full((1, 48, 52), 0.700001 if fast else 0.699999)
        return SimpleNamespace(risk=rank, raised=rank >= 0.7)

    runner._neural = fake
    a = runner.run("agreement", pair, "checked")
    assert a.rechecked and not a.raised.any() and a.measured.all() and len(calls) == 2
    assert runner.run("agreement", pair, "raw").raised.all()
    with pytest.raises(ValueError):
        runner.run("unregistered", pair)
    runner.native = None
    with pytest.raises(ValueError, match="compiled"):
        runner.run("agreement", pair, "checked")
