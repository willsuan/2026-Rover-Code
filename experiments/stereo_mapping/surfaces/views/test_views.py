"""Small target-frame geometry, schedule and prior-only transfer checks."""

from dataclasses import replace

import numpy as np
import pytest

from stereo_odometry.window.source import resolve

from ... import collect
from ...test_geometry import CAMERA, plane
from .. import FEATURES as DISK, reliability, scan
from . import FEATURES, METHODS, cart, compare, projection


def test_tilted_plane_agrees_at_both_pixel_scales():
    y, x = np.indices((19, 21), dtype=np.float32)
    d = 10.0 + 0.01 * x - 0.05 * y
    ids = np.flatnonzero(d)
    one = np.ones_like(d.ravel())
    gx, gy = one * 0.01, one * (-0.05)
    args = ids % 21, ids // 21, gx, gy, one
    errors = projection.neighbors(d, *args)
    assert len(errors) == 4
    np.testing.assert_allclose(errors, 0, atol=3e-6)
    d[5, 6] += 3
    d[5, 1] -= 1
    closer1, farther1, closer4, farther4 = projection.neighbors(d, *args)
    k = 5 * 21 + 5
    assert closer1[k] == pytest.approx(0.75, abs=2e-6)
    assert farther4[k] == pytest.approx(0.25, abs=2e-6)
    assert abs(closer4[k]) + abs(farther1[k]) < 2e-6


def test_query_features_describe_intersection_without_a_target_image():
    camera = CAMERA
    h, w = camera.shape
    y, x = np.indices((h, w), np.float32)
    z = 2.0
    n = w * h
    points = np.zeros((n, 11), np.float32)
    points[:, 0] = (x.ravel() - camera.cx_px) * (z / camera.f_px)
    points[:, 1] = (y.ravel() - camera.cy_px) * (z / camera.f_px)
    points[:, 2] = z
    points[:, 5] = 0.04
    points[:, 10] = -1
    evidence = np.zeros((n, len(DISK)), np.float32)
    surface = scan.Surface(points, evidence, None)
    index = np.arange(n).reshape(h, w)
    d = np.full((h, w), camera.f_px * camera.baseline_m / z, np.float32)
    mapped = scan.Projection(index, d)
    prior = np.full(n, 0.5, np.float32)
    features = projection.features(surface, prior, mapped, np.eye(4), camera)
    assert features.shape == (n, len(FEATURES)) == (n, len(DISK))
    assert not np.shares_memory(features, surface.features)
    i = int(camera.cy_px * w + camera.cx_px)
    assert features[i, FEATURES.index("incidence")] == 1
    assert features[i, FEATURES.index("radial_fraction")] == 0
    assert features[i, FEATURES.index("support9")] == 1
    assert features[i, FEATURES.index("prior5")] == 0.5
    assert features[i, FEATURES.index("median_gap")] == 0
    assert np.all(projection.penalty(prior, features) <= prior)
    empty = replace(mapped, winner=np.full_like(index, -1))
    with pytest.raises(ValueError, match="empty"):
        projection.features(surface, prior, empty, np.eye(4), camera)


def test_separate_camera_windows_and_gap_rejection():
    route = resolve(8)
    starts = cart.starts(route)
    assert len(starts) == 44
    assert np.min(np.diff(starts)) > cart.COUNT
    frames = [(i, i * 1000, None) for i in range(route.first, route.last + 1)]
    clips = list(cart.clips(frames, starts))
    assert [k for k, _ in clips] == starts
    first, data = clips[0]
    assert len(data) == cart.COUNT + 1
    assert data[-1][0] // 1000 == first + cart.COUNT
    data[-1] = (data[-2][0] + collect.GAP_US + 1, None)
    row, timing = cart.attempt(first, data, None)
    assert row["status"] == "gap" and timing is None
    assert not cart.summarize([row])["decision"]["promising"]
    with pytest.raises(ValueError, match="unexpected"):
        cart.starts(resolve(20))
    with pytest.raises(ValueError, match="incomplete"):
        list(cart.clips(frames[:50], starts))


def test_correlated_clips_and_held_site_rules():
    one = dict(
        matched={k: dict(accepted=10, bad=0.2) for k in METHODS},
        fixed={k: dict(accepted=10, bad=0.2, coverage=0.6) for k in METHODS},
        count=15,
    )
    result = {k: one for k in cart.GROUPS}
    assert not cart.decision(result)["promising"]
    one["matched"]["view"]["bad"] = 0.1
    assert cart.decision(result)["promising"]
    one["fixed"]["view"]["coverage"] = 0.5
    assert not cart.decision(result)["promising"]
    with pytest.raises(ValueError, match="incomplete"):
        compare.decision({})


def test_past_only_cart_projection_and_held_masks():
    pytest.importorskip("_surface_checks")
    params = dict(
        center=np.zeros(len(DISK), np.float32),
        spread=np.ones(len(DISK), np.float32),
        coef=np.linspace(0, 0.05, len(DISK) + 1, dtype=np.float32),
    )
    fixed = reliability.Model("logistic", params)
    models = dict.fromkeys(("prior", "retrained", "view"), fixed)
    history = [plane()] * cart.COUNT
    target = plane(1)
    view, count, inliers, _ = cart.forecast(history, target.left, models)
    assert count > 20 and inliers > 12
    n = int(view.mapped.support.sum())
    assert n > 1000
    for name in METHODS:
        assert view.masks[name].sum() == int(n * 0.7)
    frames = [(j, pair) for j, pair in enumerate([*history, target])]
    first, _ = cart.attempt(0, frames, models)
    frames[-1] = (cart.COUNT, replace(target, right=np.zeros_like(target.right)))
    second, _ = cart.attempt(0, frames, models)
    assert first["dense"] == second["dense"]
    assert first["hits"] == second["hits"] == n
    assert first["main"]["count"] > 1
    assert second["main"]["count"] == 0
    for key in ("fixed", "matched"):
        assert first["main"][key]["prior"]["accepted"] > 0
