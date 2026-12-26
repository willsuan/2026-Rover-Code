import numpy as np
import pytest
import torch
from . import archive, photometry as h, response, train
from .. import corpus


def test_image_surface_regions_and_gaps():
    v = (
        np.random.default_rng(7)
        .integers(1, 240, size=(1, 60, 96, 3), dtype=np.uint8)
        .repeat(4, axis=0)
    )
    prior = np.zeros((3, 2))
    x = h.evidence(v, prior)
    assert x.shape == (3, h.WIDTH)
    assert np.min(x[:, :-2].max(1)) > 0.99
    np.testing.assert_allclose(h.fixed(x), 0, atol=0.0004)
    v[0, :, 24:72] = 0
    assert h.evidence(v, prior) is None
    assert h.evidence(np.full_like(v, 70), prior) is None
    with pytest.raises(ValueError):
        h.evidence(v[:3], prior)
    with pytest.raises(ValueError):
        h.evidence(v, prior + np.inf)


def test_history_only_optical_decoder_and_mirror():
    torch.manual_seed(904)
    features = (
        np.random.default_rng(11).uniform(-0.5, 0.5, size=(4, 3, h.WIDTH)).astype("<f4")
    )
    weights = []
    predictions = []
    for _ in range(3):
        net = train.layers()
        predictions.append(
            train.predict(net, torch.from_numpy(h.views(features))).detach().numpy()
        )
        weights.append(
            archive.arrays(
                corpus.encode({k: v.numpy() for k, v in net.state_dict().items()}),
                archive.SHAPES,
                np.float32,
            )
        )
    y = h.predict(features, weights)
    np.testing.assert_allclose(y, np.mean(predictions, axis=0), atol=1e-8)
    other = h.views(features)[..., 1, :].copy()
    other[..., :-2] /= 3
    np.testing.assert_allclose(
        h.predict(other, weights), y * np.array([1, -1]), atol=1e-8
    )
    with pytest.raises(ValueError):
        h.predict(features, weights[:1])


def test_motion_innovation_stays_in_response_span():
    rng = np.random.default_rng(2)
    prior = response.Prior(
        rng.normal(size=(20, 7)), rng.normal(size=(20, 7, response.RANK)) * 0.01
    )
    for size in (1, 2):
        d = rng.uniform(-0.01, 0.01, (3, size))
        result = prior.visual(d, supported=True)
        target = result.rates - prior.mean
        basis = prior.response.reshape(-1, response.RANK)
        z = np.linalg.lstsq(basis, target.ravel(), rcond=None)[0]
        np.testing.assert_allclose(target, prior.response @ z, atol=1e-13)


def test_training_archive_denies_bad_weights_and_later_data(tmp_path):
    with pytest.raises(ValueError):
        train.observations(tmp_path, "test", pilot=False)
    with pytest.raises(ValueError):
        archive.arrays(
            corpus.encode({"0.weight": np.array([1.0])}), archive.SHAPES, np.float32
        )
    wrong = {k: np.zeros(s, dtype="<f4") for k, s in archive.SHAPES.items()}
    wrong["4.bias"][1] = np.inf
    with pytest.raises(ValueError):
        archive.arrays(corpus.encode(wrong), archive.SHAPES, np.float32)
