"""Sanity checks for the development-only image pair."""

import time
import numpy as np
import pytest
from action_latents.binocular import lens, match
from action_latents import capture
from contact_study import scenarios
from terrain_forecast import sensor


def pair(i=0, *, flat=False):
    case = scenarios.scenario(capture.SEED, "dev", i)
    rig, snap, obs = capture.history(case, capture.Surface.draw(case.image_seed))
    world = lens.World.sample(case.image_seed)
    tic = time.perf_counter()
    views = [
        lens.capture(
            world.view(rig, case.sensor, right=r, flat=flat),
            case.image_seed,
            100,
            right=r,
        )
        for r in [False, True]
    ]
    cost = time.perf_counter() - tic
    return views, sensor.ideal(rig, case.sensor), obs, cost


def test_pair():
    (left, right), gt, obs, _ = pair()
    assert left.shape == right.shape == (*lens.SIZE, 3)
    assert not np.array_equal(left, right)
    depth = match.estimate(left, right)
    assert depth.shape == gt.shape == obs["disparity"].shape
    assert depth.dtype == np.dtype("<u2")
    assert np.any(depth > 0)
    assert np.any(depth == 0)
    with pytest.raises(ValueError):
        match.estimate(left, right[..., 0])
    with pytest.raises(ValueError):
        match.estimate(left, right, limit=float("nan"))


def test_known_shift():
    left = np.random.default_rng(1536).integers(0, 256, (*lens.SIZE, 3), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:, :-16] = left[:, 16:]
    d = match.estimate(left, right)
    valid = d[d > 0]
    assert len(valid) > 3000
    assert np.median(valid) == 16 * sensor.MULTIPLIER
    same = np.zeros_like(left)
    assert not np.any(match.estimate(same, same))


def test_noise():
    x = np.full((*lens.SIZE, 3), 110, dtype=np.float32)
    assert np.array_equal(lens.capture(x, 12, 1), lens.capture(x, 12, 1))
    assert not np.array_equal(
        lens.capture(x, 12, 1), lens.capture(x, 12, 1, right=True)
    )
    with pytest.raises(ValueError):
        lens.capture(x, 12, 1, gain=0.0)
