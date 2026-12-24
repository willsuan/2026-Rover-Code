from dataclasses import replace

import numpy as np
import pytest

from .test_dataset import fixture
from .predict import Model

torch = pytest.importorskip("torch")
if torch:
    from .network import WheelModel, Recipe, training, reflect, loss
    from .train import fit, verify_selection


@pytest.mark.parametrize("vision", [False, True])
def test_cpu_parity_causality_and_input_mask(vision):
    d = fixture(4)
    t = training(d)
    torch.manual_seed(29)
    net = WheelModel(Recipe(vision=vision, paired=0))
    param = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    m = Model(vision, 12, 48, param, "a", "b")
    actual = m.predict(d.x)
    observed = net(*t[:3])
    for a, b in zip((actual.path, actual.twist, actual.tilt), observed, strict=True):
        np.testing.assert_allclose(a, b.detach().numpy(), atol=1e-6, rtol=1e-5)
    unknown = replace(
        d.x, sensors=np.zeros_like(d.x.sensors), observed=np.zeros_like(d.x.observed)
    )
    no_evidence = m.predict(unknown)
    assert not no_evidence.support.any()
    np.testing.assert_array_equal(
        no_evidence.path, d.x.baseline if vision else actual.path
    )
    altered = d.x.dynamics.copy()
    altered[:, 12:] += 0.4
    other = m.predict(replace(d.x, dynamics=altered))
    np.testing.assert_array_equal(other.path[:, :12], actual.path[:, :12])
    assert not np.array_equal(other.path[:, -1], actual.path[:, -1])
    value = loss(net, t, 0.5 if vision else 0)
    value.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_reflection_swaps_sides_and_pairs():
    d = fixture(5)
    batch = training(d)
    flags = torch.tensor([True, False, True, True, False])
    mirrored = reflect(batch, flags)
    torch.testing.assert_close(
        mirrored.sensors[:3, :, 0], batch.sensors[:3, :, 3].flip(3)
    )
    torch.testing.assert_close(mirrored.twist[:3, :, 2], -batch.twist[:3, :, 2])
    for a, b in zip(batch, reflect(mirrored, flags), strict=True):
        torch.testing.assert_close(a, b)
    x = batch.groups(torch.tensor([4, 1]))
    torch.testing.assert_close(x.path, batch.path[[12, 13, 14, 3, 4, 5]])
    with pytest.raises(ValueError):
        reflect(batch, flags[:3])


def test_training_and_invalid_configuration():
    d = fixture(16)
    dev = replace(fixture(6), split="dev", fingerprint="dev")
    recipe = Recipe(epochs=2, groups=6)
    state, curve = fit(d, dev, recipe)
    m = Model(True, 12, 48, state, "a", "b")
    verify_selection(m, dev, min(curve, key=lambda d: d["objective"]))
    with pytest.raises(ValueError):
        fit(d, replace(dev, base_model="bad"), recipe)
    with pytest.raises(ValueError):
        training(replace(d, split="test"))
    with pytest.raises(ValueError):
        Recipe(vision=False, paired=0.5)
    with pytest.raises(ValueError):
        Model(False, 12, 48, state, "a", "b")
