from dataclasses import replace

import numpy as np
import pytest

from .test_signals import fixture
from .predict import Detector
from .signals import epoch, observe, Perturbations

torch = pytest.importorskip("torch")
if torch:
    from .network import Recipe, Monitor, loss
    from .train import fit


@pytest.mark.parametrize("kind", ["temporal", "pointwise"])
def test_numpy_export_and_temporal_receptive_field(kind):
    torch.manual_seed(13)
    m = Monitor(Recipe(kind=kind, width=16))
    x = torch.randn(20, 20, 20)
    reference = m(x)
    state = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    portable = Detector(kind, 16, state)
    y = portable.logits(x.numpy())
    np.testing.assert_allclose(y, reference.detach().numpy(), atol=1e-6)
    flip = portable.logits(x.numpy()[:, ::-1])
    if kind == "pointwise":
        np.testing.assert_allclose(flip, y, atol=1e-6)
    else:
        assert np.max(abs(flip - y)) > 0.01
    loss(reference, torch.arange(20) % 5, 0.15).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    with pytest.raises(ValueError):
        Detector(kind, 32, state)


def test_small_full_training_and_partition_boundary():
    tr = fixture(256)
    dev = replace(fixture(128, 81), partition="dev", fingerprint="d")
    recipe = Recipe(width=12, epochs=2)
    detector, rows = fit(tr, dev, recipe)
    assert len(rows) == 2 and rows[1]["epoch"] == 2
    labels, seed = epoch(128, 0, 42)
    h = observe(dev, Perturbations.draw(128, seed), labels)
    for key, v in detector.scores(h).items():
        assert v.shape == (128,)
        np.testing.assert_allclose(
            detector.scores(h.take([73]))[key], v[[73]], atol=1e-5
        )
    with pytest.raises(ValueError):
        fit(dev, tr, recipe)
    with pytest.raises(ValueError):
        fit(tr, replace(dev, seed=3), recipe)
    with pytest.raises(ValueError):
        Recipe(width=0)
