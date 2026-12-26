"""Fixtures for purely visual fallback, calibration and donor selection."""

from dataclasses import replace

import numpy as np
import pytest

from .. import memory, geometry as g, rays
from ..test_geometry import CAMERA, full, plane
from . import KINDS, bank, mixture


def test_disparity_extension_leaves_measurements_alone():
    pair = plane()
    history = memory.update(pair, None)
    current = plane(2)
    step = memory.predict(history, current.left)
    raw = step.right_prior
    d = raw.d.copy()
    w = raw.weight.copy()
    sites = bank.describe(pair, current.left, step)
    supported = rays.describe(pair, current.left, raw, step.pose.current_from_previous)
    assert not np.intersect1d(sites.indices, supported.indices).size
    assert len(sites.indices) + len(supported.indices) == pair.left.size
    np.testing.assert_array_equal(d, raw.d)
    np.testing.assert_array_equal(w, raw.weight)
    np.testing.assert_array_equal(sites.border, raw.valid.ravel()[sites.indices])
    np.testing.assert_array_equal(sites.data[:, 0], pair.right.ravel()[sites.indices])
    assert sites.data.shape == (len(sites.indices), len(bank.COLUMNS))
    assert np.all(np.isfinite(sites.data))
    sampled = bank.describe(
        pair, current.left, step, rng=np.random.default_rng(4), limit=700
    )
    np.testing.assert_array_equal(
        sampled.data, sites.data[np.searchsorted(sites.indices, sampled.indices)]
    )


def test_empty_and_front_back_layers():
    history = memory.update(plane(), None)
    step = memory.predict(history, plane(1).left)
    empty = full(12)
    empty.d[:] = empty.weight[:] = 0
    filled = bank.describe(
        history.pair, plane(1).left, replace(step, right_prior=empty)
    )
    assert len(filled.indices) == CAMERA.width * CAMERA.height
    assert not filled.border.any()
    assert not filled.data[:, bank.N + 2 : bank.N + 10].any()
    np.testing.assert_allclose(
        bank.controls(filled.data)["previous"], bank.controls(filled.data)["rotation"]
    )
    d = empty.d.copy()
    d[55, 79] = 10
    d[55, 83] = 20
    sources = g.Depth(d, (d > 0).astype(np.float32))
    ids = np.array([55 * CAMERA.width + 80])
    near, mass, gap, minimum, maximum = bank.extend(sources, ids)
    assert [near.item(), mass.item(), gap.item(), minimum.item(), maximum.item()] == [
        10,
        1,
        1,
        10,
        20,
    ]


def test_robust_tensor_export_and_invalid_candidates(monkeypatch):
    paired = plane()
    current = plane(3)
    initial = memory.update(paired, None)
    step = memory.predict(initial, current.left)
    sites = bank.describe(paired, current.left, step)
    target = current.right.ravel()[sites.indices].astype(np.float32)
    x = sites.data
    monkeypatch.setattr(mixture, "EPOCHS", 2)
    for kind in KINDS:
        model, trace = mixture.fit(
            kind, (x[:500], target[:500]), (x[500:], target[500:])
        )
        assert len(trace) == 2
        other = mixture.Model(
            kind, {k: np.array(v, np.float32) for k, v in model.export().items()}
        )
        np.testing.assert_array_equal(
            model.predict(x).intensity, other.predict(x).intensity
        )
        broken = x.copy()
        broken[:, bank.N] = 0
        with pytest.raises(ValueError, match="donor"):
            other.predict(broken)
    # A high global logit cannot select a masked candidate.
    const = np.zeros(mixture.OUTPUTS, np.float32)
    const[3] = 10
    inp = np.zeros((3, len(bank.COLUMNS)), np.float32)
    inp[:, 0] = 41
    inp[:, 3] = 242
    inp[:, bank.N] = 1
    assert np.all(
        mixture.Model("global", dict(logits=const)).predict(inp).intensity == 41
    )


def test_large_sparse_lookup_matches_grid():
    x, y = g.grid(CAMERA)
    x = np.tile(x.ravel(), 4)
    y = np.tile(y.ravel(), 4)
    image = plane().left.astype(np.float32)
    np.testing.assert_array_equal(bank.gather(image, x, y), np.tile(image.ravel(), 4))
