from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from rover_dynamics import episodes as E
from rover_dynamics.run import Rig
from stereo_quality.data import Images
from stereo_odometry import motion as M, sparse as Q
from terrain_forecast import sensor as S

from . import (
    geometry as G,
    imu as I,
    render as R,
    scene as T,
    optical as O,
    photometric as P,
)


def test_gravity_and_angular_motion_only():
    a = I.Attitude([0, 0, 1])
    rates = np.tile([0.0, 0.0, 0.53], (6, 1))
    for _ in range(4):
        z = a.advance(rates)
        assert z.angle == pytest.approx(0.053)
        np.testing.assert_allclose(z.horizontal_from_previous, np.eye(3), atol=1e-7)
        np.testing.assert_allclose(
            z.velocity([0.1, 0, 0]), [np.cos(0.053 / 2), -np.sin(0.053 / 2)]
        )
    with pytest.raises(ValueError):
        a.advance(-rates)
    with pytest.raises(ValueError):
        a.advance(rates[:5])
    with pytest.raises(ValueError):
        I.Attitude([0.0, 0.0, -1.0])
    r = cv2.Rodrigues(np.array([0.15, -0.08, 0.0]))[0]
    z = I.level(r[2])
    assert z[1, 0] == 0.0
    np.testing.assert_allclose(z.T @ z, np.eye(3), atol=1.0e-12)
    np.testing.assert_allclose(z[2], r[2])


def test_both_views_align_with_known_rays_and_chassis_occludes():
    rig = Rig()
    left, right, rotation = S.optics(rig, S.Noise())
    a, b = (R.cast(rig, p, rotation) for p in (left, right))
    assert (a.which > 0).sum() > 1000
    assert np.any(b.which > 0)
    z = S.ideal(rig)
    idx = np.isfinite(z)
    assert idx.sum() > 5000
    np.testing.assert_allclose(a.axial[idx], z[idx], rtol=1e-6)
    world = a.point[idx]
    p = M.project(R.CAM, (world - left) @ rotation)
    q = M.project(R.CAM, (world - right) @ rotation)
    np.testing.assert_allclose(p, np.argwhere(idx)[:, ::-1], atol=3.0e-5)
    np.testing.assert_allclose(p[:, 1], q[:, 1], atol=3.0e-5)
    np.testing.assert_allclose(
        p[:, 0] - q[:, 0], R.CAM.f_px * R.CAM.baseline_m / z[idx], atol=4.0e-5
    )


@pytest.mark.parametrize("name", R.MATERIALS)
def test_repeatable_acquisition_and_photometric_noise(name):
    rig = Rig()
    generator = R.Renderer(82635, R.Exposure(material=name))
    a = generator.capture(rig, 0)
    b = generator.capture(rig, 0)
    np.testing.assert_array_equal(a.left, b.left)
    assert not np.array_equal(a.left, a.right)
    assert not np.array_equal(a.left, generator.capture(rig, 1).left)


def test_no_state_leakage_between_capture_and_dynamics():
    c = T.draw(5993, "gap", 0)
    x, trace = T.acquire(c)
    original = E.simulate(c.event())
    for k in vars(trace):
        np.testing.assert_array_equal(getattr(trace, k), getattr(original, k))
    assert [i for i, q in enumerate(x.frames) if q is None] == list(c.dropped)
    assert not hasattr(x, "pose")
    assert not hasattr(x, "terrain")


def test_camera_buffer_is_copied_and_cannot_bridge_a_gap():
    rig = Rig()
    a = R.Renderer(38471).capture(rig, 0)
    tracker = O.Observer(T.MOUNT)
    q = tracker.matcher.prepare(a)
    saved = q.image.left.copy()
    a.left[:] = 0
    np.testing.assert_array_equal(q.image.left, saved)
    tracker.start(q.image)
    d = I.Interval(np.eye(3), np.eye(3), 0.0)
    for i, frame in enumerate((None, q.image), 1):
        z = tracker.observe(i, frame, d)
        assert not z.solutions.any() and set(z.refusals) == {"missing_exposure"}
    z = tracker.observe(3, q.image, d)
    assert z.solutions[:, 0].all()
    assert np.max(abs(z.solutions[:, 1:3])) < 1e-6
    with pytest.raises(ValueError):
        tracker.observe(5, q.image, d)
    with pytest.raises(ValueError):
        tracker.observe(
            4, Images(replace(R.CAM, baseline_m=0.3), q.image.left, q.image.right), d
        )


def test_featureless_input_is_unobservable():
    blank = np.full(R.CAM.shape, 100, "u1")
    shot = Images(R.CAM, blank, blank)
    observer = O.Observer(T.MOUNT)
    observer.start(shot)
    z = observer.observe(1, shot, I.Interval(np.eye(3), np.eye(3), 0.0))
    assert not z.solutions.any()
    assert all(z.refusals)
    v = observer.matcher.prepare(shot)
    with pytest.raises(M.Lost):
        P.align(T.MOUNT, v, v, np.eye(4))


def test_estimated_transform_recovers_body_not_optical_origin():
    rng = np.random.default_rng(732)
    cam = R.CAM
    rig = T.MOUNT
    r = cv2.Rodrigues(np.array([0.01, -0.02, 0.07]))[0]
    displacement = np.array([0.043, 0.014, 0.012])
    d = I.Interval(r, np.eye(3), I.yaw(r))
    body = M.transform(r, displacement)
    camera = M.invert(rig.body_from_optical) @ M.invert(body) @ rig.body_from_optical
    x = rng.uniform((28.0, 15.0), (160.0, 58.0), size=(120, 2))
    z = rng.uniform(0.9, 4.6, size=120)
    target = M.apply(camera, M.bearings(cam, x) * z[:, None])
    fb = cam.f_px * cam.baseline_m
    tracks = Q.Tracks(
        x, M.project(cam, target), fb / z, fb / target[:, 2], np.zeros(120)
    )
    v = G.evaluate(rig, tracks, d, "gyro")
    np.testing.assert_allclose(v.translation, displacement, atol=1e-7)
    np.testing.assert_allclose(v.velocity, d.velocity(displacement), atol=1e-7)
    assert np.linalg.norm(camera[:3, 3] - displacement) > 0.05
    with pytest.raises(M.Lost):
        G.evaluate(rig, tracks.subset(slice(4)), d, "gyro")
