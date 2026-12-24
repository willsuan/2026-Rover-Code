from dataclasses import replace
import io
import json

import numpy as np
import pytest

from rover_replay.records import digest
from .observations import Query
from .predict import Model
from .response import Population
from .test_response import fixture

torch = pytest.importorskip("torch")
if torch:
    from .network import Adaptive, Recipe, augment, integrate, loss, samples
    from .train import export, fit


@pytest.fixture(scope="module")
def example():
    torch.manual_seed(137)
    data = fixture()
    prior = Population.fit(data)
    return data, prior, samples(data, prior.lags)


@pytest.mark.parametrize("kind", ["fixed", "linear", "adaptive", "blind"])
def test_estimator_derivatives_prefix_and_cpu_replay(example, kind):
    data, p, batch = example
    model = Adaptive(p, kind=kind, width=24)
    loss(model, batch).backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
    # Include updated (nonzero) calibration and uncertainty weights.
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(-0.001 * param.grad)
        path, y = model(*batch[:3])
        test = model(*batch[:2], batch.future[:, :6])[0]
        torch.testing.assert_close(test, path[:, :6], atol=2e-6, rtol=1e-5)
    replay = Model.from_state(kind, 24, 24, 14, export(model))
    result = replay.predict(data.query)
    np.testing.assert_allclose(result.path, path.numpy(), rtol=2e-5, atol=5e-6)
    np.testing.assert_allclose(
        result.measured, y[:, :, :3].numpy(), rtol=2e-5, atol=5e-6
    )
    h = data.query.history.take([0])
    actual = replay.condition(h).predict(data.query.plan)
    for i in (0, 5, 11):
        ref = replay.predict(Query(h, data.query.plan[i : i + 1]))
        np.testing.assert_allclose(actual.path[i], ref.path[0], rtol=1e-5, atol=1e-6)
    # After all seven action taps are zero, any response is zero.
    assert not np.any(result.twist[:, -4:])
    if kind == "blind":
        zero = replace(data.query.history, gyro=np.zeros_like(data.query.history.gyro))
        np.testing.assert_array_equal(
            result.path, replay.predict(Query(zero, data.query.plan)).path
        )


def test_noiseless_analytic_initialization_matches_reference(example):
    data, p, batch = example
    model = Adaptive(p, kind="linear")
    raw = p.predict(data.query)
    with torch.no_grad():
        path, values = model(*batch[:3])
    np.testing.assert_allclose(path.numpy(), raw.path, atol=4e-6, rtol=1e-5)
    np.testing.assert_allclose(
        values.numpy()[:, :, 3:], raw.twist, atol=4e-6, rtol=1e-5
    )


def test_mirror_augmentation_and_synthetic_reading_noise(example):
    _, _, batch = example
    torch.manual_seed(44)
    x = augment(batch, True, 0)
    neg = x.past[:, 0, 0] != batch.past[:, 0, 0]
    assert 0 < neg.sum() < len(neg)
    torch.testing.assert_close(x.field[neg, :, 0], batch.field[neg, :, 1])
    torch.testing.assert_close(x.field[neg, :, 5], -batch.field[neg, :, 5])
    torch.testing.assert_close(
        integrate(x.field[:, :, 3:]), x.path, atol=2e-6, rtol=1e-5
    )
    noisy = augment(batch, False, 1)
    assert not torch.equal(batch.readings, noisy.readings)
    for a, b in zip(batch[2:], noisy[2:], strict=True):
        assert torch.equal(a, b)


def test_fail_damaged_local_model(tmp_path, example):
    _, prior, _ = example
    params = export(Adaptive(prior, width=24))
    meta = dict(
        format="local-response-1",
        scope="simulated-mobility",
        inputs="history-encoder-yaw-100ms",
        data=dict(fit={}, dev={}),
        recipe=dict(kind="adaptive", width=24),
        p=14,
        rank=24,
    )

    def save(state):
        stream = io.BytesIO()
        np.savez(stream, **state)
        (tmp_path / "weights.npz").write_bytes(stream.getvalue())
        meta["weights"] = digest(stream.getvalue())
        (tmp_path / "model.json").write_text(json.dumps(meta))

    save(params)
    assert Model.load(tmp_path).kind == "adaptive"
    (tmp_path / "weights.npz").write_bytes(b"short")
    with pytest.raises(ValueError, match="manifest"):
        Model.load(tmp_path)
    for bad in (
        np.ones(2, dtype="f4"),
        np.zeros(3, dtype="f4"),
        np.full(3, np.nan, dtype="f4"),
    ):
        save({**params, "scale": bad})
        with pytest.raises(ValueError, match="arrays"):
            Model.load(tmp_path)


def test_training_requires_disjoint_inputs(example):
    data, _, _ = example
    cfg = Recipe(epochs=2, batch=64, seed=51)
    with pytest.raises(ValueError, match="independent"):
        fit(cfg, data, replace(data, split="dev"))
    dev = replace(fixture(27, seed=51), manifest="dev", split="dev")
    _, state, curve = fit(cfg, data, dev)
    _, again, other = fit(cfg, data, dev)
    assert curve == other
    for k in state:
        assert np.array_equal(state[k], again[k])
    with pytest.raises(ValueError):
        Recipe(width=-1)
