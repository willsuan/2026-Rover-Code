"""MuJoCo cross-check of fixture FK and contact with a compliant virtual key.

All masses, responses, loads and stiffnesses are arbitrary virtual fixtures.
Numerical sensitivities only. No external hardware or command API.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.manip.arm import Model, Feedback, NAMES, Target
from rover_replay.manip.physics import xml
from rover_replay.manip.reach import Interlock, Workspace, plan
from rover_replay.records import canonical, seal

Q = (0.0, 1.0, -1.45, 0.45, 0.0)
TARGET = Target((0.620, 0.0, 0.50), (1.0, 0.0, 0.0), 0.10)


def check_fk(arm, count=1000):
    model = mj.MjModel.from_xml_string(xml(arm))
    data = mj.MjData(model)
    rng = np.random.default_rng(441)
    errors = []
    for _ in range(count):
        q = tuple(
            map(
                float,
                rng.uniform([-1.0, -0.5, -2.0, -1.7, -2.0], [1.0, 1.9, 1.4, 1.5, 2.0]),
            )
        )
        data.qpos[:5] = q
        mj.mj_forward(model, data)
        chain = arm.forward(q)
        errors.append(
            [
                math.dist(chain.tip, data.site("tip").xpos),
                math.dist(chain.axis, data.site("tip").xmat.reshape(3, 3)[:, 0]),
            ]
        )
    e = np.max(errors, axis=0)
    if max(e) > 1e-9:
        raise ValueError("FK disagreement")
    return dict(samples=count, max_position_m=float(e[0]), max_axis_norm=float(e[1]))


def trial(arm, offset, dt, bias, scale):
    stamp = Stamp(1, 300)
    f = Feedback(
        stamp, 1, arm.calibration, NAMES, Q, (True,) * 5, (0.0005,) * 5, "measured"
    )
    scene = Workspace()
    lock = Interlock(1, stamp, 0, "probe", scene.revision, True, True, True)
    path = plan(arm, scene, f, lock, TARGET, 300, 1, "probe")
    m = mj.MjModel.from_xml_string(xml(arm, offset, dt))
    data = mj.MjData(m)
    data.qpos[:5] = Q
    mj.mj_forward(m, data)
    samples = []

    def advance(q):
        data.ctrl[:] = q
        if bias:
            data.qfrc_applied[:5] = data.qfrc_bias[:5]
        mj.mj_step(m, data)
        samples.append(
            [
                data.time,
                float(data.qpos[5]),
                *data.site("tip").xpos,
                float(np.max(np.abs(data.qpos[:5] - q))),
            ]
        )

    for k, (a, b) in enumerate(zip(path.points, path.points[1:]), 1):
        duration = scale * arm.minimum_duration(a, b)
        steps = max(1, math.ceil(duration / dt))
        for j in range(1, steps + 1):
            t = j / steps
            fraction = t**3 * (10 - 15 * t + 6 * t * t)
            advance(np.array(a) + fraction * (np.array(b) - a))
        if k in (path.contact_index, len(path.points) - 1):
            for _ in range(round(0.22 / dt)):
                advance(np.array(b))
    rows = np.asarray(samples)
    if not np.isfinite(rows).all():
        raise ValueError("invalid physics state")
    travel = rows[:, 1]
    return dict(
        offset_m=offset,
        timestep_s=dt,
        duration_scale=scale,
        following_ok=bool(rows[:, -1].max() <= 0.012),
        ideal_bias_compensation=bias,
        pressed=bool(travel.max() >= 0.002),
        released=bool(abs(travel[-1]) < 0.0001),
        peak_travel_m=float(travel.max()),
        end_travel_m=float(travel[-1]),
        peak_following_rad=float(rows[:, -1].max()),
        elapsed_s=float(rows[-1, 0]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--xml", type=Path)
    args = p.parse_args()
    arm = Model()
    result = dict(
        scope="synthetic",
        mujoco=mj.__version__,
        fk=check_fk(arm),
        trials=[
            trial(arm, offset, dt, bias, scale)
            for scale in (1.0, 1.5)
            for dt in (0.001, 0.002)
            for offset, bias in [
                (0.0, True),
                (0.003, True),
                (0.018, True),
                (0.0, False),
            ]
        ],
    )
    for row in result["trials"]:
        if row["duration_scale"] == 1.5 and row["ideal_bias_compensation"]:
            if not (
                row["following_ok"]
                and row["released"]
                and row["pressed"] == (row["offset_m"] < 0.01)
            ):
                raise ValueError("contact or tracking regression")
    if args.output:
        seal(args.output, canonical(result) + b"\n")
    if args.xml:
        seal(args.xml, xml(arm).encode())
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
