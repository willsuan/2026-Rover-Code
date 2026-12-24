"""Independent stop receipts, camera validity, and spatial witness tests."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from rover_dynamics.run import Trace, Rig
from rover_dynamics.scene import Scene
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose
from rover_replay.horizon import Up
from rover_replay.post_lock import PostLock
from rover_replay.records import Profile
from trajectory_study.course import course
from trajectory_study.simulate import TICKS
from . import arrival as a, capture, optics, physical, target


def stationary(distance=1.22):
    scene = capture.draw(161309, 0, course(161309, "test", 0).route)
    camera = optics.lens("wide")
    x, y = scene.post.east - distance, scene.post.north
    state = Rig().observe()
    state = replace(state, pose=np.array([x, y, 0.0]), qpos=state.qpos.copy())
    state.qpos[:2] = [x, y]
    trace = Trace.stack([(0.0, 0.0)] * TICKS, [state] * (TICKS + 1))
    return scene, capture.record(trace, scene, camera), camera


@pytest.fixture(scope="module")
def recording():
    return stationary()


def test_accept_after_three_and_expire_before_the_oldest_dependency(recording):
    scene, tape, device = recording
    out = capture.estimate(scene, tape, device)
    assert out.indicated and out.seen == 3
    assert out.xy == pytest.approx([scene.post.east, scene.post.north], abs=0.025)
    assert 0.4 <= out.near_m < 0.73 < out.far_m <= 1.0
    assert out.expires_ms == scene.request.stop_ms + 78
    assert capture.estimate(scene, tape, device, delay=77).indicated
    assert not capture.estimate(scene, tape, device, delay=78).indicated
    assert not capture.estimate(scene, tape, device, held=True).indicated
    assert capture.estimate(scene, tape, device, delay=10).reason == "receipt_time"
    a1, b = scene.request.map_xy
    moved = replace(scene.request, prior=(a1 + 0.21, b))
    assert (
        capture.estimate(replace(scene, request=moved), tape, device).reason
        == "survey_disagreement"
    )


@pytest.mark.parametrize("distance,why", [(1.4, "far_bound"), (1.08, "near_bound")])
def test_both_bracket_limits_can_be_stricter_than_rectangle(distance, why):
    scene, tape, device = stationary(distance)
    assert capture.estimate(scene, tape, device, rule="legacy").indicated
    out = capture.estimate(scene, tape, device)
    assert out.reason == why


@pytest.mark.parametrize(
    "key", ["imu", "encoder", "nonfinite", "yaw", "request", "pose", "run", "jump"]
)
def test_motion_cannot_be_erased_by_three_good_images(recording, key):
    scene, tape, device = recording
    mid = tape.motion[3]
    changes = {
        "encoder": dict(rates=(0.0, 0.0, 0.26, 0.0, 0.0, 0.0)),
        "imu": dict(yaw_rate=0.06),
        "nonfinite": dict(yaw_rate=np.inf),
        "yaw": dict(pose=Pose(mid.pose.x, mid.pose.y, 0.07)),
        "request": dict(demand=(0.0, 0.05)),
        "pose": dict(pose=Pose(mid.pose.x + 0.05, mid.pose.y, 0.0)),
        "run": dict(run=mid.run + "-other"),
        "jump": dict(stamp=replace(mid.stamp, ms=mid.stamp.ms + 1)),
    }
    corrupt = replace(
        tape, motion=tape.motion[:3] + (replace(mid, **changes[key]),) + tape.motion[4:]
    )
    assert not capture.estimate(scene, corrupt, device).indicated


def change(tape, packet, *, confirm=True):
    receipts = tape.receipts
    if confirm:
        receipts = (receipts[0], packet.fingerprint(), receipts[2])
    return replace(
        tape, receipts=receipts, packets=(tape.packets[0], packet, tape.packets[-1])
    )


@pytest.mark.parametrize(
    "key",
    [
        "wrong_id",
        "stale",
        "stop",
        "serial",
        "shift",
        "timestamp",
        "tag",
        "stream",
        "payload",
        "repeat",
        "unseen",
        "drop",
        "cut",
        "future",
        "skew",
        "wrong_depth",
    ],
)
def test_freshness_pairing_and_identity(recording, key):
    scene, tape, device = recording
    p, q = tape.packets[:2]
    v = q.image
    if key == "wrong_id":
        scene = replace(scene, request=replace(scene.request, marker=7))
    if key == "stale":
        scene = replace(scene, request=replace(scene.request, epoch=2))
    if key == "stop":
        scene = replace(
            scene, request=replace(scene.request, stop_ms=scene.request.stop_ms + 200)
        )
    if key == "serial":
        q = replace(q, serial="other")
    if key == "shift":
        q = replace(q, received=tape.packets[-1].received + 5)
    if key == "timestamp":
        v = replace(v, stamp=Stamp(1, 1, 1))
    if key == "tag":
        v = replace(v, calibration="different")
    if key == "stream":
        q = replace(q, run="other")
    if key == "payload":
        gray = v.gray.copy()
        gray[0, 0] ^= 1
        v = replace(v, gray=gray)
    if key == "repeat":
        v = replace(v, gray=p.image.gray, depth=p.image.depth)
    if key == "unseen":
        v = replace(v, gray=np.full_like(v.gray, 103))
    if key == "drop":
        v = replace(v, seq=3)
    if key == "future":
        q = replace(q, received=scene.request.stop_ms + 27)
    if key == "skew":
        q = replace(q, up=replace(q.up, stamp=Stamp(1, q.up.stamp.ms - 10, 1)))
    if key == "wrong_depth":
        v = replace(v, depth=v.depth * 1.035)
    bad = change(tape, replace(q, image=v), confirm=key != "payload")
    if key == "cut":
        bad = replace(tape, packets=tape.packets[1:])
    assert not capture.estimate(scene, bad, device).indicated


def test_both_phases_have_distinct_evidence_and_time(recording):
    scene, arrival, wide = recording
    req, early, h = capture.departure(course(161309, "test", 0), scene)
    crop = optics.lens("crop")
    assert h.at(req, 2026) is not None
    assert h.at(req, 2025) is None and h.at(req, 2079) is None
    assert h.at(replace(req, marker=6), 2026) is None
    assert h.at(scene.request, 2026) is None
    assert h.at(replace(req, map_xy=(2.0, 0.0)), 2026) is None
    assert target.visual(req, h, 2079).xy is None
    assert not a.check(req, early, crop.horizon, now=2026).indicated
    assert not a.check(scene.request, early, wide.horizon, now=10226).indicated
    assert a.sight(req, arrival, crop.horizon, now=2026).xy is None
    assert a.sight(req, early, wide.horizon, now=2026).xy is None
    with pytest.raises(ValueError):
        PostLock(Profile.read(), wide.horizon.rig, 3, 1, fit_baseline_m=0.0)


@pytest.mark.parametrize("wheel", ["cylinder", "sphere"])
def test_physical_envelopes_hold_across_joint_articulation(wheel):
    import mujoco as mj

    rng = np.random.default_rng(24937)
    rig = Rig(Scene(wheel=wheel, payload_kg=25.0, payload_xy=(0.33, 0.27)))
    m, d = rig.model, rig.data
    ids = np.flatnonzero(m.geom_bodyid)
    for _ in range(200):
        # Roll-pitch rotation with horizontal forward axis in world xz.
        phi, theta = rng.uniform(-0.20, 0.20, 2)
        cr, sr = math.cos(0.5 * phi), math.sin(0.5 * phi)
        cp, sp = math.cos(0.5 * theta), math.sin(0.5 * theta)
        d.qpos[3:7] = [cp * cr, cp * sr, sp * cr, -sp * sr]
        d.qpos[rig.hinges] = rng.uniform([-0.61, -0.78] * 2, [0.61, 0.78] * 2)
        mj.mj_fwdPosition(m, d)
        up = Up(Stamp(1, 100), tuple(map(float, 9.81 * optics.chassis(d.qpos)[2])))
        point = rng.uniform([0.8, -0.55], [1.75, 0.55])
        lo, hi = a.witnesses(point, up.horizontal())
        xy = (d.geom_xpos[ids, :2] - d.qpos[:2] - point)[None]
        R = d.geom_xmat[ids, :6].reshape(1, -1, 2, 3)
        true = physical.closest(xy, R, ids, m)
        assert lo <= true.lo_m and true.hi_m <= hi
