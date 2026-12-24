"""A lost exposure cannot become a fabricated match."""

import numpy as np
import pytest
from visual_motion import profile
from stereo_quality.data import Images
from . import edges as E

UP = np.array([0.0, 0.0, 1.0])
REQUESTS = np.zeros((E.BLOCK, 2))
RATES = np.zeros((E.BLOCK + 1, 3))


def view(flat=False):
    x = np.random.default_rng(24).integers(0, 256, (120, 192), dtype=np.uint8)
    if flat:
        x.fill(128)
    return Images(profile.load()[1].calibration, x, x.copy())


def drive(mode, skip, n=20, *, blank=False):
    first = view(blank)
    frames = [None if i in skip else object() if i % 2 else first for i in range(n + 1)]
    return E.arrays(
        E.acquire(UP, np.zeros((n * 5, 2)), np.zeros((n * 5 + 1, 3)), frames, mode=mode)
    )


def test_masks_and_odd_exposures():
    full = drive("dense", [])
    sparse = drive("sparse", [])
    two = drive("short", [])
    np.testing.assert_array_equal(full["valid"].sum(0), [10, 6])
    np.testing.assert_array_equal(sparse["valid"].sum(0), [10, 2])
    np.testing.assert_array_equal(two["valid"].sum(0), [10, 0])
    for other in (sparse, two):
        for k in ("anchor", "valid", "strong", "statistics", "delta"):
            np.testing.assert_array_equal(full[k][:, 0], other[k][:, 0])
    np.testing.assert_array_equal(full["delivered"], np.arange(20) % 2 == 1)
    assert np.all(full["anchor"][::2] == -1)


def test_missing_returns_use_each_anchor_at_most_once():
    # Blank earlier views must never produce measured motion.
    blank = drive("dense", [], blank=True)
    assert (
        not blank["valid"].any()
        and not blank["strong"].any()
        and not blank["delta"].any()
    )
    x = drive("dense", {0, 2, 4, 8, 10, 12, 14, 20})
    assert list(x["anchor"][5]) == [-1, -1]
    assert list(x["anchor"][15]) == [6, -1]
    assert list(x["anchor"][17]) == [16, -1]
    assert list(x["anchor"][19]) == [-1, -1]
    assert not drive("sparse", range(1, 15), n=16)["valid"].any()


def test_buffer_owns_pixels():
    f = view()
    keep = view()
    front = E.Frontend(UP, f)
    f.left.fill(0)
    front.update(1, REQUESTS, RATES, None)
    update = front.update(2, REQUESTS, RATES, keep)
    assert update.edges.strong[0]
    update.pose[:] = np.nan
    assert np.isfinite(front.update(3, REQUESTS, RATES, None).pose).all()


@pytest.mark.parametrize("cause", ["odd", "clock", "wrong", "angular", "order"])
def test_bad_stream_aborts(cause):
    front = E.Frontend(UP, None)
    if cause == "clock":
        front.update(1, REQUESTS, RATES, None)
        with pytest.raises(ValueError):
            front.update(2, REQUESTS, RATES + 0.5, None)
    else:
        with pytest.raises(ValueError):
            front.update(
                2 if cause == "order" else 1,
                REQUESTS[:4] if cause == "wrong" else REQUESTS,
                RATES * np.nan if cause == "angular" else RATES,
                view() if cause == "odd" else None,
            )
    with pytest.raises(ValueError, match="aborted"):
        front.update(1, REQUESTS, RATES, None)
