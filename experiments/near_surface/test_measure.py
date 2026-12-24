"""Temporal support, table invariance and registration faults."""

from dataclasses import replace
from collections import Counter
import numpy as np
import pytest

from . import archive as A, measure as M


@pytest.fixture(scope="module")
def capture():
    item = A.T.Scene(41353000, "empty", "holes")
    rgb, z, pairs, _ = A.images(item, (5, 9), False)
    return pairs[5], rgb[:, :5], z[:, :5]


def test_timing_prefix_and_no_future_data(capture):
    pair, rgb, z = capture
    scene = A.T.Scene(41353000, "empty", "holes")
    a, b, short, _ = A.images(scene, (5,), False)
    np.testing.assert_array_equal(rgb, a)
    np.testing.assert_array_equal(z, b)
    f, raw = M.measure(pair, rgb, z)
    g, measured = M.measure(short[5], a, b)
    assert f == g and raw.dtype == np.dtype("<f2")
    np.testing.assert_array_equal(raw, measured)
    assert np.isfinite(M.statistic(raw)).all()
    assert not M.statistic(raw)[~M.REGION].any()


@pytest.mark.parametrize(
    "kind",
    [
        "focal",
        "swap",
        "rotation",
        "reflection",
        "depth",
        "color",
        "mixed",
        "missing",
        "tilt",
        "drift",
    ],
)
def test_observation_refusal(capture, kind):
    pair, rgb, z = capture
    z = z.copy()
    v = pair[0]
    if kind == "focal":
        v = replace(v, image=replace(v.image, focal=1))
    elif kind == "rotation":
        v = replace(v, rig=replace(v.rig, rotation=v.rig.rotation * 1.01))
    elif kind == "reflection":
        v = replace(v, rig=replace(v.rig, rotation=-v.rig.rotation))
    elif kind == "swap":
        v = pair[1]
    elif kind == "depth":
        z[0, 4, 20, 20] = np.inf
    elif kind == "color":
        rgb = rgb.copy()
        rgb[0, -1, 7, 7] = 255
    elif kind == "mixed":
        z = z[:, :4]
    elif kind == "missing":
        z[0, 1] = np.nan
    elif kind == "tilt":
        v = replace(v, rig=replace(v.rig, rotation=np.eye(3)))
    else:
        z[0, 3] += 0.012
    with pytest.raises(ValueError):
        M.measure((v, pair[1]), rgb, z)


def test_single_pixel_cannot_create_spatial_support(capture):
    pair, _, _ = capture
    basis = M.G.reference(pair)
    rays = M.rays(pair[0], basis)
    # A level table observed from the very same camera, with independent
    # common offsets. One isolated foreground sample never counts.
    depth = np.broadcast_to(rays.floor_distance, (5, 160, 160)).copy()
    coord = tuple(np.argwhere(rays.region & ~rays.reference)[0])
    depth[(slice(1, None), *coord)] = np.nan
    keep, mean, stat, support, _ = M.temporal(rays, depth)
    which = np.flatnonzero(
        np.ravel_multi_index(coord, rays.region.shape) == np.flatnonzero(rays.region)
    )[0]
    assert (
        not keep[which]
        and mean.max() == 0.0
        and not stat.any()
        and support.min() == 1.0
    )
    varied = depth + np.linspace(-0.003, 0.003, 5)[:, None, None] / rays.cosine
    np.testing.assert_allclose(M.temporal(rays, varied)[1], mean, atol=1.0e-9)
    for n in (5, 9):
        z = np.broadcast_to(rays.floor_distance, (n, 160, 160)).copy()
        z[(slice(None), *coord)] -= 0.005 / rays.cosine[coord]
        keep, mean, stat, support, _ = M.temporal(rays, z)
        assert keep.all() and len(mean) == rays.region.sum()
        assert mean[which] == pytest.approx(0.005)
        assert np.count_nonzero(stat) == 1


def test_controlled_shadows_and_distinct_windows():
    a, x = A.collect("small", 3, True)
    b, y = A.collect("pattern", 3, True)
    assert a["original"] == b["original"] and a["color"] != b["color"]
    assert a["depth"] == b["depth"] and a["issues"] == ["", ""]
    assert np.array_equal(x["inputs"][:, :, :6], y["inputs"][:, :, :6])
    assert not np.array_equal(x["inputs"], y["inputs"])
    assert all(np.array_equal(x[k], y[k]) for k in x if k != "inputs")
    batch = {k: v[None] for k, v in x.items()}
    A.check(batch, 1, 2)
    batch["valid"][0, 0] = 0
    with pytest.raises(ValueError):
        A.check(batch, 1, 2)


def test_balanced_and_disjoint_except_matched_intervention():
    seen = set()
    for pilot in (True, False):
        for name in A.PARTS:
            cells = Counter()
            for i in range(A.count(name, pilot)):
                item, layout, lengths = A.fixture(name, i, pilot)
                if name == "pattern":
                    assert (item, layout, lengths) == A.fixture("small", i, pilot)
                else:
                    assert item.seed not in seen
                    seen.add(item.seed)
                if name == "cal":
                    assert not item.obstacles()
                cells[item.style, layout, lengths] += 1
            if not pilot:
                if name in (*A.FIT, "dev"):
                    assert len(cells) == 108
                for (_, layout, _), count in cells.items():
                    if name not in ("small", "pattern", "cal"):
                        assert count == (2 if layout == "small" else 1) * min(
                            cells.values()
                        )
            with pytest.raises(ValueError):
                A.fixture(name, -1, pilot)
