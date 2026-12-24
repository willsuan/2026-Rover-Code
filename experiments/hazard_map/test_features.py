import numpy as np
import pytest

from terrain_forecast import sensor
from . import world, dataset, corpus, features as f


def test_reduction_excludes_missing_and_permits_even_counts():
    a = np.zeros((world.FRAMES, *sensor.SHAPE), np.uint16)
    a[:, 0, :6] = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 401, 0, 0, 0],
            [211, 0, 201, 0, 0],
            [215, 207, 0, 0, 65000],
            [45000, 65000, 0, 64000, 62000],
            [505, 507, 501, 65432, 1],
        ]
    ).T
    fused, n, span = f.reduction(a)
    np.testing.assert_array_equal(n[0, :6], np.arange(6))
    np.testing.assert_array_equal(fused[0, :6], [0, 0, 206, 215, 63000, 505])
    assert span[0, 2] == 10 / 16 and span[0, 5] == 65431 / 16
    b = f.reduction(a[::-1])
    for x, y in zip((fused, n, span), b):
        np.testing.assert_array_equal(x, y)
    for bad in (a[:-1], a.astype(float), a[:, :, :-1], None):
        with pytest.raises(ValueError):
            f.reduction(bad)


def test_empty_input_stays_unknown():
    view = f.project(np.zeros((world.FRAMES, *sensor.SHAPE), np.uint16))
    assert not view.channels.any() and not f.measured(view.channels).any()
    assert view.preview.reason


def test_features_maintain_the_analytic_grid():
    pytest.importorskip("mujoco")
    for i in range(5):
        stack, _ = world.render(184149, "dev", i)
        patch = f.project(stack)
        mask = f.measured(patch.channels)
        assert mask.any()
        np.testing.assert_array_equal(mask, patch.preview.field[1] > 0)
        np.testing.assert_allclose(
            patch.channels[0, mask] * 0.10, patch.preview.field[0, mask], atol=3e-8
        )
        assert np.isfinite(patch.channels).all()
        assert np.all(patch.channels[1] <= patch.channels[0]) and np.all(
            patch.channels[0] <= patch.channels[2]
        )
        assert np.all(patch.channels[2] <= patch.channels[3])


def test_cache_checked_and_readonly(tmp_path):
    pytest.importorskip("mujoco")
    src = tmp_path / "src"
    out = tmp_path / "layers"
    corpus.build(src, corpus.recipe(271045, "dev", 3, 2))
    got = dataset.build(src, "dev", out)
    assert got == dataset.build(src, "dev", out, verify=True)
    d = dataset.read(out, "dev", baselines=True)
    assert len(d.height) == 3 and d.identity == got
    assert d.single.shape == d.fused.shape == (3, 2, *f.PLAN)
    assert not d.features.flags.writeable
    for i in range(3):
        stack, target = world.render(271045, "dev", i)
        np.testing.assert_array_equal(
            f.project(stack).channels.astype("f2"), d.features[i]
        )
        np.testing.assert_array_equal(target, d.height[i])
    assert dataset.read(out, "dev").single is None
    bad = {k: getattr(d, k).copy() for k in dataset.dimensions(3)}
    bad["features"][0, 0, 2, 4] = np.inf
    with pytest.raises(ValueError):
        dataset.check(bad, 3)
    bad["features"][0, 0, 2, 4] = 0
    bad["observed"][1] = not bad["observed"][1]
    with pytest.raises(ValueError):
        dataset.check(bad, 3)
