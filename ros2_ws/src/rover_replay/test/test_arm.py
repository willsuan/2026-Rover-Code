from dataclasses import replace
import math

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.manip.arm import Model, Feedback, Target, NAMES
from rover_replay.manip.calibration import calibrate, evaluate, fixture
from rover_replay.manip.reach import Workspace, Box, Interlock, plan, monitor


ARM = Model()
SEED = (0.0, 1.0, -1.45, 0.45, 0.0)
ST = Stamp(3, 330, 1)
WORLD = Workspace()
F = Feedback(
    ST, 11, ARM.calibration, NAMES, SEED, (True,) * 5, (0.001,) * 5, "measured"
)
LOCK = Interlock(31, ST, 0, "probe", WORLD.revision, True, True, True)
KEY = Target((0.62, 0.07, 0.5), (1.0, 0.0, 0.0), 0.21)
GROUND = Target((0.49, 0.06, 0.08), (0.0, 0.0, -1.0), 0.11)


def test_analytic_round_trip():
    rng = np.random.default_rng(174)
    model = replace(ARM, zero=(0.01, 0.02, -0.005, 0.01))
    for _ in range(200):
        q = tuple(
            map(
                float,
                rng.uniform(
                    [-0.45, 0.42, -1.32, -0.1, -0.5], [0.5, 0.86, -0.55, 0.5, 0.5]
                ),
            )
        )
        sol = model.forward(q)
        result = model.solutions(Target(sol.tip, sol.axis, 0.0, q[-1]), q)
        assert result and result[0] == pytest.approx(q, abs=1e-7)


def test_limits_and_underactuation():
    arm = Model(3)
    assert not arm.solutions(KEY, SEED[:3])
    assert not arm.solutions(GROUND, SEED[:3])
    assert not ARM.solutions(replace(KEY, point=(2.0, 0.0, 0.5)), SEED)
    assert not ARM.solutions(
        replace(KEY, point=(0.55, 0.33, 0.52), half_angle=0.08), SEED
    )
    with pytest.raises(ValueError):
        arm.solutions(replace(KEY, roll=0.1), SEED[:3])
    with pytest.raises(ValueError):
        arm.forward((0, 0, math.nan))


@pytest.mark.parametrize(
    "change",
    [
        dict(provenance="requested"),
        dict(provenance="integrated"),
        dict(calibration="other"),
        dict(names=NAMES[::-1]),
        dict(referenced=(True,) * 4 + (False,)),
        dict(sigma_rad=(0.0,) * 5),
        dict(stamp=Stamp(3, 270)),
        dict(stamp=Stamp(2, 330)),
        dict(seq=0),
        dict(q=(0.0, 0.0, 0.0, 0.0, 4.0)),
    ],
)
def test_feedback(change):
    with pytest.raises(ValueError):
        plan(ARM, WORLD, replace(F, **change), LOCK, KEY, 330, 3, "probe")


@pytest.mark.parametrize(
    "change",
    [
        dict(base_stationary=False),
        dict(base_permit=True),
        dict(stop=True),
        dict(generation=0),
        dict(reference_checked=False),
        dict(stationary_since=200),
        dict(workspace_revision="bench-v2"),
        dict(hold_confirmed=False),
        dict(tool_id="hook"),
    ],
)
def test_interlock(change):
    with pytest.raises(ValueError):
        plan(ARM, WORLD, F, replace(LOCK, **change), KEY, 330, 3, "probe")


@pytest.mark.parametrize("goal", [GROUND, KEY])
def test_retreat_and_checkpoint(goal):
    p = plan(ARM, WORLD, F, LOCK, goal, 330, 3, "probe")
    assert p.exit == p.points[1] and p.duration_s > 0
    assert ARM.forward(p.contact).tip == pytest.approx(goal.point)
    assert all(WORLD.sweep(ARM, a, b) for a, b in zip(p.points, p.points[1:]))
    for k in range(2, p.contact_index + 1):
        assert (
            math.dist(ARM.forward(p.points[k]).tip, ARM.forward(p.points[k - 1]).tip)
            <= 0.0041
        )
    observed = replace(F, q=p.contact)
    measured = monitor(
        ARM, WORLD, p, p.contact_index, observed, LOCK, 330, 3, "probe", 10
    )
    assert measured.tip == pytest.approx(goal.point)
    for sample, lock, last in [
        (F, LOCK, 10),
        (observed, LOCK, 11),
        (observed, replace(LOCK, generation=32), 10),
    ]:
        with pytest.raises(ValueError):
            monitor(ARM, WORLD, p, p.contact_index, sample, lock, 330, 3, "probe", last)
    with pytest.raises(ValueError):
        plan(ARM, WORLD, F, LOCK, goal, 330, 3, "probe", 0.0)


def test_sweep_catches_interior_collision():
    q = (0.0, 0.8, -1.0, 0.2, 0.0)
    p = ARM.forward(q).tip
    box = Box(tuple(v - 0.01 for v in p), tuple(v + 0.01 for v in p))
    world = Workspace((box,))
    a, c = (-0.22, *q[1:]), (0.22, *q[1:])
    assert world.clear(ARM, a) and world.clear(ARM, c)
    assert not world.sweep(ARM, a, c)
    assert not world.clear(ARM, q)
    with pytest.raises(ValueError):
        plan(
            ARM,
            Workspace((Box((0.59, -1.0, 0.1), (0.65, 1.0, 1.0)),)),
            F,
            LOCK,
            KEY,
            330,
            3,
            "probe",
        )


def test_calibration_derivatives():
    params = np.array([0.36, 0.32, 0.1, 0.41, 0.009, 0.001, 0.008, -0.004])
    q = np.array([SEED, (-0.4, 0.8, -1.27, 0.76, 0.2)])
    xyz, j = evaluate(q, params)
    for n in range(len(params)):
        delta = np.eye(len(params))[n] * 1e-6
        diff = (evaluate(q, params + delta)[0] - evaluate(q, params - delta)[0]) / (
            2e-6
        )
        assert np.allclose(diff, j[:, :, n], atol=1e-8)
    assert xyz.shape == (2, 3)


def test_calibration():
    raw = fixture()
    report = calibrate(raw)
    assert report.heldout_p95_m < 0.001 < report.initial_p95_m
    assert len(report.flagged) == 5
    rows = raw.decode().splitlines()
    with pytest.raises(ValueError):
        calibrate(raw + rows[1].encode() + b"\n")
    same = (
        [rows[0]]
        + [f"sample{i}," + rows[1].split(",", 1)[1] for i in range(24)]
        + rows[-20:]
    )
    with pytest.raises(ValueError, match="unobservable"):
        calibrate("\n".join(same).encode())
