"""Independent cylinder and linkage checks against the pinned six-wheel fixture."""

from dataclasses import replace
import math
import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from rover_replay import clearance as C
from rover_dynamics.run import Rig
from rover_dynamics.snapshot import read
from rover_dynamics.scene import Scene
from post_approach.test_arrival import stationary
from . import audit as a, inspection as i


def test_profile_matches_mechanism():
    snapshot = read()
    assert snapshot["wheel"] == {"radius": C.RADIUS, "width": 2 * C.WIDTH}
    s = snapshot["links"]
    rig = Rig()
    assert tuple(rig.hinges) == i.HINGES
    for j, side in enumerate(("left", "right")):
        assert s["rocker_" + side]["xyz"] == [0, C.PIVOTS[j], 0]
        keys = ["bogie_" + side] + [
            f"wheel_{k}_{side}" for k in ("front", "middle", "rear")
        ]
        for u, name in enumerate(keys):
            x, y, z = s[name]["xyz"]
            assert (x, z) == C.LINKS[j][u]
            assert C.PIVOTS[j] + y == pytest.approx(
                C.PIVOTS[j] if u == 0 else C.AXLES[j]
            )
            assert rig.model.geom("arm_" + name).size[0] == C.BAR
    assert np.linalg.norm([0.44, 0.36, 0.21]) < 0.62
    assert (
        max(np.hypot(C.REACH, C.AXLES - C.PIVOTS)) + math.hypot(C.RADIUS, C.WIDTH)
        < 0.71
    )


def test_level_side_projection_on_true_boundary():
    p = C.Projection(np.eye(3))
    # Nearest y on the left front cylinder is exactly 0.510.
    post = [0.452, 1.11]
    lo, hi = p.bounds(post)
    assert lo == pytest.approx(0.6, abs=1e-8) and hi > 0.6
    z = C.Projection(np.eye(3), C.Articulation((0.0,) * 4, 0.0))
    assert z.bounds(post) == pytest.approx([0.6, 0.6], abs=1e-8)
    assert p.bounds([0.0, 0.0])[0] == 0


def test_sagittal_envelopes_for_arbitrary_angles():
    ref = a.Reference(Scene(payload_kg=18.0, payload_xy=(-0.33, 0.27)))
    for H, angles, q, eps in a.samples(215701, 256):
        gap = ref.actual(H, angles, q)
        projections = a.projected(H, angles, eps)
        lo, hi = projections["support"].bounds(q)
        for name in ("support", "angle", "loose"):
            x, y = projections[name].bounds(q)
            assert lo <= x < gap.lo_m + i.PAD
            assert gap.hi_m - i.PAD < y <= hi
    assert i.PAD > 0.14 * (1 - math.cos(math.pi / 128)) + 2e-6


def test_violated_encoder_error_can_invalidate_geometry():
    v = a.check(921329, 64)
    assert v["reports"]["bias"]["violations"] > 0
    assert all(y["violations"] == 0 for k, y in v["reports"].items() if k != "bias")


def test_faulty_inputs():
    for h in (
        np.diag((1.0, 1.0, -1.0)),
        np.full((3, 3), np.nan),
        a.frame(0.36, 0),
        np.eye(2),
    ):
        with pytest.raises(ValueError):
            C.Projection(h)
    for angles, tol in (
        ((0.1,) * 3, 0.01),
        ((float("nan"),) * 4, 0.1),
        ((0.1,) * 4, -0.1),
        ((0.0,) * 4, 0.26),
    ):
        with pytest.raises(ValueError):
            C.Articulation(angles, tol)
    p = C.Projection(np.eye(3))
    for q in ((1,), (0, 30), (0, np.nan)):
        with pytest.raises(ValueError):
            p.bounds(q)


def test_only_distance_changes():
    scene, tape, camera = stationary(1.08)
    sensors = i.measurements(np.zeros(4), 731)
    z = i.recheck(scene, tape, camera, False, sensors)
    assert z["original"].reason == "near_bound"
    assert z["support"].indicated
    for k, t in z.items():
        assert replace(t, near_m=None, far_m=None, reason="") == replace(
            z["original"], near_m=None, far_m=None, reason=""
        )
    held = i.recheck(scene, tape, camera, True, {})
    assert all(x.reason == "hold" for x in held.values())
    bad = replace(tape, receipts=tape.receipts[::-1])
    refused = i.recheck(scene, bad, camera, False, {})
    assert all(x.reason == "association" for x in refused.values())


def test_each_exposure_uses_its_own_uncertainty():
    obs = (
        i.Axis((0.7, 0.2), 0.03),
        i.Axis((0.7, 0.21), 0.08),
        i.Axis((0.7, 0.20), 0.06),
    )
    result = i.determine(obs, lambda xy: (0.47, 0.91))
    assert result[2] == "near_bound"
    assert result[:2] == pytest.approx([0.39 - i.PAD, 0.99 + i.PAD])
    with pytest.raises(ValueError):
        i.determine(obs[:1], lambda p: (0.1, 0.9))
    with pytest.raises(ValueError):
        i.determine(obs, lambda p: (0.4, np.nan))
