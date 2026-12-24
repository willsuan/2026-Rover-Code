"""Geometry, common overlap, ordering and deployment boundaries."""

from __future__ import annotations
import numpy as np
import pytest

from stereo_quality.data import Images
from .. import imu, profile
from . import metric as M, spectrum, features as F, model, alignment, observer


def test_translation_sign_and_subpixel_peak():
    rng = np.random.default_rng(53)
    shape = (M.HEIGHT, M.WIDTH)
    padded = rng.normal(0, 18, tuple(n + 2 * M.RADIUS for n in shape)).astype("f4")
    i, j = M.RADIUS - 5, M.RADIUS + 8
    current = padded[i : i + M.HEIGHT, j : j + M.WIDTH]
    a = M.Raster(padded, np.ones_like(padded))
    b = M.Raster(current, np.ones_like(current))
    grids = ((a, b), (a, b))
    for m in (M.conventional(grids), spectrum.match(grids)):
        np.testing.assert_allclose(m.both.shift, [0.16, -0.1], atol=0.001)
        assert m.both.best > 0.90 and m.both.margin > 0.6
    y, x = np.mgrid[-M.RADIUS : M.RADIUS + 1, -M.RADIUS : M.RADIUS + 1]
    q = 1.0 - 0.1 * ((y - 0.1) ** 2 + (x + 0.3) ** 2)
    np.testing.assert_allclose(
        M.refine(q, M.RADIUS, M.RADIUS), [-0.006, 0.002], atol=1e-12
    )


def test_no_overlap_or_uniform_pixels():
    z = np.zeros((M.HEIGHT, M.WIDTH), "f4")
    a = M.Raster(np.pad(z, M.RADIUS), np.pad(z, M.RADIUS))
    b = M.Raster(z + 2, np.ones_like(z))
    for v in (M.conventional(((a, b), (a, b))), spectrum.match(((a, b), (a, b)))):
        assert not v.both.valid and not v.guarded and not F.accepted(v)
    e = M.Exposure(
        np.full((2, 2, 120, 192), 157, "u1"),
        np.stack([np.eye(3)] * 2),
        np.array([0.6, 0.02]),
        9,
    )
    assert observer.estimate(e, "guarded").weight == 0
    assert alignment.hypothesis(e).status == "unknown"


def test_known_pitch_roll_height_and_grid_projection():
    mount = profile.load()[1]
    cam = mount.calibration
    base = imu.level(np.array([0.03, 0.025, 0.998]))
    for change in ([0.0, 0.0, 0.0], [0.012, -0.045, 0.04], [-0.06, 0.07, -0.035]):
        adjusted = alignment.adjusted(mount, change)
        a = adjusted.body_from_optical
        up = base[2]
        h = 0.414 + up @ a[:3, 3]
        plane = -(a[:3, :3].T @ up) * (cam.baseline_m * cam.f_px / h)
        np.testing.assert_allclose(
            alignment.recover(mount, plane, up), change, atol=1e-12
        )
        pts = []
        for eye in (0, 1):
            p = M.project(adjusted, base, [0.0, 0.0], [0.9, -0.7], eye) @ np.array(
                [22.0, 33.0, 1.0]
            )
            pts.append(p[:2] / p[2])
        assert abs(pts[0][1] - pts[1][1]) < 1e-12
        ray = np.array(
            [(pts[0][0] - cam.cx_px) / cam.f_px, (pts[0][1] - cam.cy_px) / cam.f_px, 1]
        )
        assert abs(pts[0][0] - pts[1][0] - plane @ ray) < 1e-12


def fixture():
    rng = np.random.default_rng(2107)
    weights = {k: rng.normal(0, 0.2, v) for k, v in model.expected().items()}
    weights["constant"][:] = 0.7
    for name in F.COUNTS:
        weights[name + "_scale"][:] = 1.0
    return model.Model(weights, "projected_context")


def test_direction_and_bound_kept_in_batch_and_single():
    learned = fixture()
    rng = np.random.default_rng(777)
    x = rng.standard_normal((67, F.COUNTS["context"]))
    for method in F.FITTED:
        y = learned.fraction(method, x)
        assert np.all(y >= 0) and np.all(y <= 1)
        np.testing.assert_allclose(
            y,
            np.array([learned.fraction(method, a[None])[0] for a in x]),
            atol=1e-14,
            rtol=0.0,
        )
    bad = dict(learned.weights, constant=np.array([1.01]))
    with pytest.raises(ValueError):
        model.Model(bad, "context")
    x[0, 2] = np.inf
    with pytest.raises(ValueError):
        learned.fraction("appearance", x)


def test_raw_dispatch_matches_cache_including_abstention():
    cam = profile.load()[1].calibration
    rng = np.random.default_rng(5427)
    pixels = rng.integers(0, 256, (2, 2, *cam.shape), dtype="u1")
    learned = fixture()
    for images in (np.zeros_like(pixels), np.stack([pixels[1], pixels[1]])):
        e = M.Exposure(images, np.stack([np.eye(3)] * 2), np.array([0.04, -0.02]), 7)
        v = F.measure(e)
        changes = F.variants({k: z[None] for k, z in v.arrays().items()}, learned)
        for method, d in changes.items():
            pred = observer.estimate(e, method, learned)
            np.testing.assert_allclose(pred.correction, d[0], atol=1e-12, rtol=0.0)
            if not images.any():
                assert pred.weight == 0 and pred.reason


def test_camera_track_rejects_bad_timing_and_reused_buffers():
    mount = profile.load()[1]
    img = np.full(mount.calibration.shape, 125, dtype="u1")
    pair = Images(mount.calibration, img, img)
    y = observer.Tracker(np.array([0.0, 0.0, 1.0]), pair, "guarded")
    img.fill(112)
    inputs = (np.zeros((5, 2)), np.zeros((6, 3)))
    assert y.update(1, *inputs, None).adjustment is None
    point = y.update(2, *inputs, pair)
    assert point.adjustment.weight == 0 and point.pose == point.prior.motion.pose
    assert np.all(point.exposure.pixels[0] == 125) and np.all(
        point.exposure.pixels[1] == 112
    )
    with pytest.raises(ValueError):
        y.update(4, *inputs, pair)
    with pytest.raises(ValueError, match="aborted"):
        y.update(3, *inputs, pair)
