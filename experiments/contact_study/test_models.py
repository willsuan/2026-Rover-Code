import io
import numpy as np
import pytest

from rover_replay.records import canonical, digest
from . import predict as p, classical


def test_logistic_penalty_rare_class_and_constant_columns():
    rng = np.random.default_rng(711)
    x = rng.standard_normal((1000, 16))
    x[:, 3] = 0.2
    event = x[:, 0] + rng.standard_normal(len(x)) * 0.4 > 1.6
    fit = classical.coefficients(x, event, 1e-4)
    p.check_shapes("ridge", fit)
    score = p.logistic(x, fit)
    assert abs(score.mean() - event.mean()) < 1e-6
    assert score[event].mean() > score[~event].mean() + 0.25
    assert fit["scale"][3] == 0.005
    for y in (event.astype(int), event & False, event | True):
        with pytest.raises(ValueError):
            classical.coefficients(x, y, 0.0001)


def test_discrete_survival_against_hand_product():
    rates = np.zeros((3, 20))
    rates[1, 3] = -np.log(0.9)
    rates[1, 5] = -np.log(0.7)
    rates[2, :] = 100.0
    np.testing.assert_allclose(p.event_probability(rates), [0.0, 1.0 - 0.9 * 0.7, 1.0])
    rates[0, 1] = -1e-8
    with pytest.raises(ValueError):
        p.event_probability(rates)


def test_symmetric_side_models_and_blind_ablation():
    rng = np.random.default_rng(7709)
    w = {k: rng.normal(size=s, scale=0.1).astype("f4") for k, s in p.PARAMS.items()}
    p.check_shapes("paired", w)
    x = rng.normal(size=(18, 20, 2, 50)).astype("f4")
    rates = p.contact_rates(x, w)
    np.testing.assert_allclose(rates, p.contact_rates(x[:, :, ::-1], w), atol=1e-6)
    altered = x.copy()
    altered[..., :-8] = 0.0
    np.testing.assert_array_equal(
        p.contact_rates(altered, w), p.contact_rates(x, w, blind=True)
    )
    assert not np.allclose(rates, p.contact_rates(altered, w))
    with pytest.raises(ValueError):
        p.contact_rates(x[:, :, :1], w)
    with pytest.raises(ValueError):
        p.check_shapes("temporal", {**w, "out.weight": np.ones((1, 24), "f8")})


def test_loss_respects_partial_observation_and_timing():
    torch = pytest.importorskip("torch")
    from .network import loss

    events = torch.tensor([[0, 2, 20]])
    rates = torch.full((3, 20), 0.1, dtype=torch.float64, requires_grad=True)
    value = loss(rates, events, paired=False)
    cost = -np.log1p(-np.exp(-0.1))
    first = (cost + (0.2 + cost) + 2) / 3
    end = (-2 * np.log1p(-np.exp(-2)) + 2) / 3
    assert float(value.detach()) == pytest.approx(first + 0.5 * end, abs=1e-9)
    value.backward()
    assert rates.grad[1, 2] < 0 and rates.grad[1, 1] > 0 and rates.grad[2, 19] > 0
    assert rates.grad[1, 3] == rates.grad[1, 19]
    assert loss(rates, events, paired=True).detach() > value.detach()
    # No discordant siblings means the ranking term contributes exactly zero.
    zeros = torch.full((1, 3), 20)
    assert torch.equal(
        loss(rates, zeros, paired=False), loss(rates, zeros, paired=True)
    )


@pytest.mark.parametrize("blind", [False, True])
def test_arbitrary_weights_match_torch_including_boundaries(blind):
    torch = pytest.importorskip("torch")
    from .network import Survival

    torch.manual_seed(884129)
    x = torch.randn((13, 20, 2, 50))
    x[0, 0, 0, 0] = 9.0
    x[-1, -1, 1, 1] = -7.0
    m = Survival(blind=blind)
    w = {k: v.numpy() for k, v in m.state_dict().items()}
    observed = p.contact_rates(x.numpy(), w, blind=blind)
    with torch.no_grad():
        expected = m(x).numpy()
    np.testing.assert_allclose(observed, expected, rtol=3e-6, atol=1e-8)


def test_manifest_binds_split_context_and_numeric_weights(tmp_path):
    w = {k: np.zeros(s, dtype=np.float64) for k, s in p.LINEAR.items()}
    w["scale"][:] = 1.0
    output = io.BytesIO()
    np.savez(output, **w)
    blob = output.getvalue()
    data = tmp_path / "weights.npz"
    data.write_bytes(blob)
    info = dict(
        format="contact-net-1",
        scope="synthetic",
        name="ridge",
        context="a" * 64,
        training={"fit": "b" * 64, "dev": "c" * 64},
        weights=digest(blob),
    )
    doc = tmp_path / "model.json"
    doc.write_bytes(canonical(info) + b"\n")

    def load(**kwargs):
        return p.Model.load(tmp_path, "ridge", context="a" * 64, **kwargs)

    model = load()
    assert not model.weights["mean"].flags.writeable
    with pytest.raises(ValueError):
        load(manifest="0" * 64)
    with pytest.raises(ValueError):
        p.Model.load(tmp_path, "ridge", context="x" * 64)
    data.write_bytes(blob[:-1])
    with pytest.raises(ValueError, match="digest"):
        load()
    data.write_bytes(blob)
    info["training"]["dev"] = info["training"]["fit"]
    doc.write_bytes(canonical(info) + b"\n")
    with pytest.raises(ValueError, match="incompatible"):
        load()


def test_logistic_solution_unchanged_by_repeated_observations():
    # More than 10,000 observations exposed a sum/mean mismatch in the
    # Armijo condition even though the Newton direction was unchanged.
    rng = np.random.default_rng(46)
    x = rng.normal(size=(192, 16))
    y = x[:, 3] + rng.normal(size=len(x)) > 1.4
    first = classical.coefficients(x, y, 1e-4)
    repeated = classical.coefficients(x.repeat(64, 0), y.repeat(64), 1e-4)
    for key in first:
        np.testing.assert_allclose(first[key], repeated[key], rtol=1e-8, atol=1e-9)
