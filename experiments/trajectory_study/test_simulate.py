from dataclasses import replace

import numpy as np
import pytest

from .course import course, PARTS, DECISIONS
from .route import MOVING
from .planner import Predictors

mj = pytest.importorskip("mujoco")
if mj:
    from . import simulate
    from .simulate import evaluate
    from rover_dynamics.run import Rig, Motor


def test_paired_design_keeps_target_vehicle_and_draws():
    reference = course(412, "test", 3)
    for name in PARTS[2:]:
        variant = course(412, name, 3)
        assert reference.route == variant.route
        assert variant.ground.payload_kg == reference.ground.payload_kg
        for attr in ("poses", "sensors", "images", "proposals"):
            np.testing.assert_array_equal(
                getattr(reference, attr), getattr(variant, attr)
            )
        if name == "poor_view":
            assert (
                variant.motor == reference.motor and variant.ground == reference.ground
            )
            assert variant.outages.sum() == 4
    assert course(412, "dev", 3).route != reference.route
    with pytest.raises(ValueError):
        course(1, "in_sample", 0)


def test_full_physics_and_no_teacher_forcing():
    c = course(54713, "dev", 1)
    out = evaluate(c, "kinematic", Predictors())
    assert len(out.events) == DECISIONS and out.held_at is None
    assert not out.trace.commands[MOVING * 5 :].any()
    for e in out.events:
        np.testing.assert_array_equal(
            out.trace.commands[e.at * 5 : e.at * 5 + 10],
            np.repeat(e.decision.requests[:2], 5, axis=0),
        )
    rig = Rig(c.ground, Motor(**c.motor))
    replay = rig.run(np.vstack([np.zeros((100, 2)), out.trace.commands]))
    np.testing.assert_array_equal(replay.qpos[100:], out.trace.qpos)
    np.testing.assert_array_equal(replay.normal[100:], out.trace.normal)
    # Perturb the later pose observations. Every preceding decision must match.
    noise = c.poses.copy()
    noise[15:, 1] += 0.1
    alternate = evaluate(replace(c, poses=noise), "kinematic", Predictors())
    np.testing.assert_array_equal(
        out.trace.commands[:150], alternate.trace.commands[:150]
    )
    assert not np.array_equal(out.trace.commands[150:], alternate.trace.commands[150:])


def test_contact_latches_after_a_single_tick(monkeypatch):
    class Contact(Rig):
        steps = 0

        def tick(self, left, right):
            state = super().tick(left, right)
            self.steps += 1
            return replace(state, belly=self.steps == 243)

    monkeypatch.setattr(simulate, "Rig", Contact)
    out = evaluate(course(54713, "dev", 1), "feedback", Predictors())
    assert out.held_at == 143 and out.reason == "contact"
    assert out.trace.commands[142].any() and not out.trace.commands[143:].any()
    assert out.metrics()["body_contact"] and not out.metrics()["success"]
    assert len(out.events) == 15
