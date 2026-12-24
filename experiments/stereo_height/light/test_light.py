"""Balanced pair and counterfactual tests independent of a fitted network."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import data, evaluate, schedule as S


@pytest.mark.parametrize("arm", S.ARMS)
def test_budget_and_coverage(arm):
    z = list(S.draws(96, arm))
    assert len(z) == 20
    for j in range(0, 20, 2):
        block = np.vstack(z[j : j + 2]).reshape(-1, 2)
        np.testing.assert_array_equal(
            np.sort(block[:, 0] * 96 + block[:, 1]), np.arange(192)
        )
    first = np.stack(z)
    assert first.shape == (20, 3, 32, 2)
    if arm in ("paired", "consistent"):
        np.testing.assert_array_equal(first[:, :, :16, 1], first[:, :, 16:, 1])
        assert not first[:, :, :16, 0].any() and first[:, :, 16:, 0].all()
    else:
        for a in first:
            np.testing.assert_array_equal(np.sort(a[:, :, 1].ravel()), np.arange(96))
    mate = {
        "mixed": "mixed_depth",
        "mixed_depth": "mixed",
        "paired": "consistent",
        "consistent": "paired",
    }[arm]
    np.testing.assert_array_equal(first, np.stack(list(S.draws(96, mate))))


def test_robust_threshold_ties():
    grid = [dict(threshold=k, lit=0.9, plain=0.4) for k in S.predict.GRID]
    grid[2].update(lit=0.61, plain=0.61)
    grid[4].update(lit=0.61, plain=0.74)
    result = S.select(grid)
    assert result["threshold"] == grid[4]["threshold"] and result["iou"] == 0.61
    with pytest.raises(ValueError):
        S.select(grid[::-1])


def test_scene_matching():
    a = SimpleNamespace(spec=dict(part="test", seed=4), height=np.ones((5, 3)))
    b = SimpleNamespace(spec=dict(part="weak", seed=4), height=np.ones((2, 3)))
    data.match(a, b)
    b.height[1, 1] = 0.01
    with pytest.raises(ValueError):
        data.match(a, b)
    with pytest.raises(ValueError):
        data.training(None, None, "plain", True, "depth")


def test_change_in_gap_uses_same_draws():
    rng = np.random.default_rng(5)
    keys = {n for p in evaluate.COMPARISONS for n in p}
    counts = {k: rng.integers(1, 10, (21, 11)) for k in keys}
    d = evaluate.paired(counts, counts, samples=197)
    assert d["gap_change.iou"] == dict(value=0.0, interval95=[0.0, 0.0])
    with pytest.raises(ValueError):
        evaluate.paired(counts, {**counts, "mixed": counts["mixed"] + 1}, samples=10)


def test_consistency_masks_unavailable_views():
    torch = pytest.importorskip("torch")
    from . import train

    x = torch.zeros((4, 2, 2, 2))
    y = torch.full((4, 2, 2), 0.11)
    x[2, 0] = 1.0
    x.requires_grad_()
    assert train.consistency(x, y, torch.tensor([False, True])).item() == 0
    delta = train.consistency(x, y, torch.tensor([True, False]))
    delta.backward()
    assert delta.item() > 0 and (x.grad[0, 0] < 0).all() and (x.grad[2, 0] > 0).all()
    assert not x.grad[[1, 3]].any() and not x.grad[:, 1].any()
