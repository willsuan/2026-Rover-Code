import math
from dataclasses import replace

import numpy as np
import pytest

from perception.post_observation import Rejected, observe_post
from perception.post_prism import observe_prism
from rover_replay.camera import Rig, Post, render
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose, Footprint
from rover_replay.localization import Localizer, Motion
from rover_replay.post_lock import PostLock, LocalPost, project, approach, in_band
from rover_replay.prism_trial import prism_trial
from rover_replay.records import Profile


def image(angle=0.0, seq=1, ms=0, **kwargs):
    return render(
        Rig(),
        Pose(-0.3, -0.035, 0.0),
        (Post(2.0, 0.0, 0.83, math.pi + angle, 1),),
        Stamp(1, ms, 1),
        seq,
        np.random.default_rng(117 + seq),
        **kwargs,
    )


def test_seam_has_two_consistent_faces():
    v = image(math.pi / 3)
    with pytest.raises(Rejected, match="multiple_markers"):
        observe_post(v.gray, v.depth, v.camera, 1, 0.15)
    result = observe_prism(v.gray, v.depth, v.camera, 1, 0.15, 0.20)
    assert result.faces == 2 and result.max_center_gap_m < 0.025
    assert result.optical_m == pytest.approx((0.0, 0.06, 2.0), abs=0.01)


@pytest.mark.parametrize("seed", [134, 553, 1492])
def test_views(seed):
    summary = prism_trial(seed, 10)["by_case"]
    for case in ("duplicate", "wrong_id", "occluded", "scale"):
        assert not summary[case]["prism"]["eligible"]
    v = summary["clear"]["prism"]
    assert v["within_10cm"] >= 9 and v["p95_px"] <= 2


def new():
    lock = PostLock(Profile.read(), Rig(), 1, 1)
    odom = Localizer(Pose(0.0, 0.0, 0.0), 1, "x")
    for ms in range(20, 221, 20):
        odom.motion(Motion(Stamp(1, ms), (0.0,) * 6, 0.0))
    return lock, odom


def test_lock_ttl_and_occlusion():
    lock, odom = new()
    for i in range(3):
        v = image(seq=i + 1, ms=i * 60)
        assert lock.observe(120 + i * 10, v, odom, 0.0, 0.0)
    assert lock.target(140) is not None
    assert lock.expires == 198 and lock.target(197) and lock.target(198) is None
    assert (
        lock.observe(200, image(seq=4, ms=180, occluded=True), odom, 0.0, 0.0) is None
    )
    assert lock.reason == "no_marker"


@pytest.mark.parametrize(
    "bad",
    [
        dict(seq=0),
        dict(depth_stamp=Stamp(1, 35)),
        dict(stamp=Stamp(2, 20)),
        dict(calibration="wrong"),
        dict(depth_stamp=Stamp(1, 20, 2)),
        dict(stamp=Stamp(1, 250)),
    ],
)
def test_reject_bad_image_context(bad):
    lock, odom = new()
    assert lock.observe(40, replace(image(ms=20), **bad), odom, 0.0, 0.0) is None
    assert lock.target(40) is None


def test_motion_compensation_and_joint_covariance():
    rig = Rig(mount=Pose(0.28, 0.06, 0.05))
    start = Pose(1.2, -0.41, 0.2)
    end = start.integrate(0.6, 0.5, 0.12)
    c = np.diag([0.0001] * 5)
    p, sigma = project((0.09, 0.0, 2.0), start, rig, c, 0.001, 0.6, 0.5)
    true_xy = start.compose(rig.mount).point(2.0, -0.09)
    assert p == pytest.approx(true_xy)
    assert math.dist(end.local(*p), rig.mount.point(2.0, -0.09)) > 0.10
    c[0, 4] = c[4, 0] = -0.00008
    _, other = project((0.09, 0.0, 2.0), start, rig, c, 0.001, 0.6, 0.5)
    assert abs(other - sigma) > 0.001
    with pytest.raises(ValueError):
        project((0.0, 0.0, 1.0), start, rig, np.zeros((5, 5)), 0.001, 0.6, 0.0)


def test_nearest_margin_and_uncertainty():
    goal = LocalPost(Stamp(1, 0), 1, (1.3, 0.01), 0.025, 1, 0.89, 0.01)
    base = Pose(0.0, 0.0, 0.0)
    body = Footprint()
    assert in_band(goal, base, body)
    assert approach(goal, base, body)[0].state == "settle"
    assert not in_band(replace(goal, sigma_m=0.1), base, body)
    with pytest.raises(ValueError):
        approach(replace(goal, xy=(1.0, 0.0)), base, body)


def test_secondary_search_never_drops_a_conflict(monkeypatch):
    import perception.post_prism as prism

    original = np.array(
        [[[10.0, 10.0], [15.0, 10.0], [15.0, 30.0], [10.0, 30.0]]], np.float32
    )
    wider = original.copy()
    wider[0, [1, 2], 0] += 2
    other = original + np.array([35.0, 0.0], np.float32)
    frame = np.zeros((80, 80), np.uint8)
    monkeypatch.setattr(
        prism, "_candidates", lambda image, w: ([wider, other], np.array([1, 1]))
    )
    result = prism._complement(frame, [original], 1)
    assert len(result) == 2 and np.array_equal(result[0], wider)
    monkeypatch.setattr(prism, "_candidates", lambda image, w: ([wider], np.array([1])))
    assert len(prism._complement(frame, [original, other], 1)) == 2
    monkeypatch.setattr(prism, "_candidates", lambda image, w: ([wider], np.array([2])))
    with pytest.raises(Rejected, match="wrong_marker"):
        prism._complement(frame, [original], 1)


def test_refit_keeps_pixel_centers_and_native_depth(monkeypatch):
    import perception.post_prism as prism

    v = image()
    native, ids = prism._candidates(v.gray)
    assert len(ids) == 1
    reference = observe_prism(v.gray, v.depth, v.camera, 1, 0.15, 0.20, rescan=False)

    def scaled_only(view, window=13):
        if view.shape == v.gray.shape:
            raise Rejected("no_marker")
        return [(native[0] + 0.5) * 2 - 0.5], ids

    monkeypatch.setattr(prism, "_candidates", scaled_only)
    assert observe_prism(v.gray, v.depth, v.camera, 1, 0.15, 0.20) == reference
    with pytest.raises(Rejected, match="no_marker"):
        observe_prism(v.gray, v.depth, v.camera, 1, 0.15, 0.20, rescan=False)
    with pytest.raises(Rejected):
        observe_prism(v.gray, v.depth + 0.15, v.camera, 1, 0.15, 0.20)
    with pytest.raises(Rejected):
        observe_prism(v.gray, np.full_like(v.depth, np.nan), v.camera, 1, 0.15, 0.20)


def test_refit_cannot_erase_a_conflict_or_reuse_an_assignment(monkeypatch):
    import perception.post_prism as prism

    v = image()
    native, ids = prism._candidates(v.gray)
    scaled = (native[0] + 0.5) * 2 - 0.5

    def search(view, window):
        if view.shape == v.gray.shape:
            return native, ids
        return [scaled], np.array([2])

    monkeypatch.setattr(prism, "_candidates", search)
    with pytest.raises(Rejected, match="wrong_marker"):
        prism._complement(v.gray, native, 1, resample=True)
    monkeypatch.setattr(
        prism, "_candidates", lambda im, w: ([native[0], native[0]], np.array([1, 1]))
    )
    with pytest.raises(Rejected, match="ambiguous_match"):
        prism._complement(v.gray, native, 1, resample=True)
