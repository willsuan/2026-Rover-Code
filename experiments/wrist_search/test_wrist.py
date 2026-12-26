"""Free yaw must preserve the grasp, camera budget, limits and refusals."""

from copy import deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest
from grip_depth.contact import DESTINATION
from grip_depth.placement import Landing
from rover_replay.records import canonical, parse

from . import reader as R, trial as T


@dataclass(frozen=True)
class Motion:
    choice: object
    landing: Landing
    frames: int = 5
    proposed: bool = True


def example(*, blocked=True):
    anchor = np.array([0.48, 0.08, 0.276])
    contact = SimpleNamespace(point=anchor, angle=0.0)

    def pose(delta):
        point = tuple(anchor + [delta, 0, 0])
        return SimpleNamespace(anchor=SimpleNamespace(point=point), chosen=contact)

    poses = tuple((delta, pose(delta)) for delta in (0.0, -0.003, 0.003))
    pick = poses[0][1]
    action = Motion(SimpleNamespace(pick=pick), Landing(True, (-0.015, 0.0), 1, 1, 0.0))
    actions = np.zeros((R.C.K, 4), np.float32)
    actions[0] = [-15, 0, -15, 0]
    obstacles = (
        np.array([np.array(DESTINATION[:2]) + [0.244, -0.012]])
        if blocked
        else np.empty((0, 2))
    )
    return R.E.Scene(
        action, (action,), np.zeros(R.C.STATE, np.float32), actions, poses, obstacles
    )


class Model:
    def __init__(self):
        self.inputs = []

    def predict(self, state):
        self.inputs.append(state.copy())
        return R.E.Estimate(np.zeros(2), 0.8)


def test_new_motion_checked_against_every_measured_center():
    scene = example()
    model = Model()
    plans, calls = R.review(scene, [0, 0], model)
    for k, v in plans.items():
        assert v["trigger"]
        T.check_family(parse(canonical(v)), k == "geometry")
    assert calls["fixed"].error_mm > 5 and calls["fixed_veto"] is None
    assert calls["guarded"].guarded and calls["guarded"].turn != calls["fixed"].turn
    assert calls["guarded_veto"] == calls["guarded"]
    for option in calls.values():
        if not option:
            continue
        d = option.release
        assert d.choice == scene.source.choice and d.frames == scene.source.frames
        assert R.C.admissible(d, d.landing.offset_m, scene.poses, scene.obstacles)
        if option.guarded:
            assert R.sensitivity(scene, d) == 15
    assert all(
        np.array_equal(np.delete(v, 4), np.delete(scene.state, 4)) for v in model.inputs
    )
    assert np.array_equal(scene.state, np.zeros_like(scene.state))


def test_standalone_selectors_preserve_their_command():
    scene = example()
    _, joint = R.review(scene, [0, 0], Model())
    for k, option in joint.items():
        _, one = R.review(scene, [0, 0], Model(), (k,))
        assert (one[k] is None) == (option is None)
        if option:
            assert one[k].release == option.release
    if joint["limited"]:
        assert abs(joint["limited"].turn - joint["fixed"].turn) <= R.LIMIT
    assert joint["coarse"].turn in R.COARSE


def test_retain_an_admitted_point_without_search():
    scene = example(blocked=False)
    families, calls = R.review(scene, [2, -1], Model())
    assert all(
        not group["history"] and not group["trigger"] for group in families.values()
    )
    assert calls["fixed"].error_mm < 1e-5
    assert all(v.release == calls["fixed"].release for v in calls.values())
    with pytest.raises(ValueError):
        R.review(scene, [13, 0], Model())
    with pytest.raises(ValueError):
        R.review(scene, [0, 0], Model(), ("unknown",))


def test_no_alternative_from_a_hold_or_missing_envelope():
    scene = example()
    hold = R.E.Scene.hold(replace(scene.source, proposed=False))
    families, calls = R.review(hold, [1, 2], Model())
    assert not families and set(calls.values()) == {None}
    missing = replace(scene, poses=())
    families, calls = R.review(missing, [0, 0], Model())
    assert all(not group["options"] for group in families.values())
    assert calls["guarded"].release == calls["fixed"].release
    assert calls["guarded_veto"] is None


def test_independent_jitter_check_rejects_the_edge_of_the_turn_range():
    scene = example(blocked=False)
    assert R.sensitivity(scene, scene.source) == 15
    assert R.sensitivity(scene, R.rotated(scene.source, R.MAX_TURN)) == 10
    with pytest.raises(ValueError):
        R.rotated(scene.source, 1.01)


def test_local_culling_keeps_every_reachable_point():
    rng = np.random.default_rng(32)
    disks = np.array([[0.0, 0.0, 20.0], [12.0, 5.0, 39.0]])
    for _ in range(40):
        bounds = rng.uniform(-30, 30, (20, 2))
        space = R.P.Domain(
            disks, np.column_stack((bounds, bounds + rng.uniform(0.1, 10, (20, 2))))
        )
        goal = rng.uniform(-23, 23, 2)
        cut, _ = R.reachable(space, goal, 0.0)
        for point in goal + rng.uniform(-3, 3, (100, 2)):
            assert bool(cut and cut.contains(point)) == space.contains(point)
    blocked = R.P.Domain(disks, np.array([[-6.0, -6.0, 6.0, 6.0]]))
    assert R.reachable(blocked, np.zeros(2), 0) == (None, "blocked")
    assert R.reachable(blocked, np.array([30, 30]), 0) == (None, "out_of_reach")


def test_different_choice_or_missing_guard_is_rejected():
    plans, _ = R.review(example(), [0, 0], Model())
    old = plans["camera"]
    changed = deepcopy(old)
    changed["indices"]["guarded"] = "fixed"
    with pytest.raises(ValueError, match="assignment"):
        T.check_family(changed, False)
    changed = deepcopy(old)
    changed["options"][changed["indices"]["guarded"]]["checks"] = 14
    with pytest.raises(ValueError, match="proposal"):
        T.check_family(changed, False)


def test_original_capture_and_commands_remain_reproducible():
    # Reuse a prior development scene, outside all held wrist groups.
    cv.setNumThreads(1)
    b = R.E.Readers.load()
    item = replace(T.T.fixture("matched", 16), seed=1288100016)
    views = T.calibrate.unpack(item)
    q = T.marker(item.seed)
    evidence, receipt, scene, calls = T.freeze(views, q, b)
    assert calls["fixed"] == R.R.choose(scene, q, b.model, "projected").release
    assert (
        calls["fixed_geometry"]
        == R.R.choose(scene, q, b.model, "projected_geometry").release
    )
    row = dict(
        index=16,
        scene=T.asdict(item),
        evidence=evidence,
        receipt=receipt,
        results=T.execute(item, calls, q),
    )
    data = T.vector(parse(canonical(row)))
    assert data.shape == (len(R.METHODS), len(T.EVENTS))
    row["evidence"]["marker_mm"][0] += 1
    with pytest.raises(ValueError, match="marker"):
        T.vector(row)


def test_pilot_and_full_splits_are_disjoint():
    seen = set()
    for pilot in (False, True):
        for part, n in T.SIZES.items():
            for i in range(12 if pilot else n):
                item = T.fixture(part, i, pilot)
                assert item.seed not in seen
                seen.add(item.seed)
                assert np.linalg.norm(T.marker(item.seed)) <= 12
    assert len(seen) == 492
