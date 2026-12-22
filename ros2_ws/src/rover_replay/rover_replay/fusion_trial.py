"""Matched-input evaluation of delayed fixes. Truth only enters sensors and scoring."""

from dataclasses import replace
import math

import numpy as np

from .clock import Stamp
from .drive import Geometry, Plant, Response
from .geometry import Pose, wrap
from .localization import Fix, Localizer, Motion
from .records import natural


def fusion_trial(seed=721, ticks=2000):
    rng = np.random.default_rng(natural(seed))
    natural(ticks, 100, 30000)
    start = Pose(0.0, 0.0, 0.15)
    plant = Plant(
        start,
        Geometry(0.132, 0.133, 1.015),
        Response(2, 0.12, 0.97),
        Response(3, 0.135, 1.02),
    )
    geom = Geometry()
    estimators = {
        name: Localizer(start, 1, "enu") for name in ("dead", "restamped", "capture")
    }
    errors = {name: [] for name in estimators}
    q = {}
    rejected = jump_count = escaped = heading_rejections = 0
    delay = 240
    for tick in range(1, ticks + 1):
        ms = 20 * tick
        demand = geom.sides(
            0.73 + 0.16 * math.cos(tick / 135), 0.34 * math.sin(tick / 100) + 0.06
        )
        old = plant.v, plant.w
        plant.step(
            *demand,
            enabled=True,
            grip=(0.955, 0.950) if 550 < tick < 730 else (1.0, 1.0),
        )
        gyro = (old[1] + plant.w) * 0.5 + 0.012 + float(rng.normal(0, 0.002))
        rates = tuple(
            float(x) for x in np.asarray(plant.rates) + rng.normal(0, 0.014, 6)
        )
        motion = Motion(Stamp(1, ms, 1), rates, gyro)
        for obj in estimators.values():
            obj.motion(motion)
        if tick % 10 == 0:
            a, b = plant.pose.point(*estimators["capture"].antenna)
            bad = tick % 230 == 0
            fix = Fix(
                Stamp(1, ms, 1),
                a + float(rng.normal(0, 0.045)) + (4.0 if bad else 0.0),
                b + float(rng.normal(0, 0.045)),
                0.045,
                "enu",
                wrap(
                    plant.pose.yaw
                    + float(rng.normal(0, 0.018))
                    + (1.1 if tick % 170 == 0 else 0.0)
                ),
                0.018,
            )
            q[ms + delay] = fix, bad
        if ms in q:
            fix, jump = q.pop(ms)
            result = estimators["capture"].fix(fix, ms)
            estimators["restamped"].fix(replace(fix, stamp=Stamp(1, ms, 1)), ms)
            rejected += int(not result.accepted)
            jump_count += int(jump)
            escaped += int(jump and result.accepted)
            heading_rejections += int(result.accepted and not result.heading_used)
        if ms >= 1000:
            for name, obj in estimators.items():
                p = obj.global_pose
                errors[name].append(
                    (
                        math.hypot(p.x - plant.pose.x, p.y - plant.pose.y),
                        abs(wrap(p.yaw - plant.pose.yaw)),
                    )
                )
    return dict(
        scope="synthetic",
        seed=seed,
        ticks=ticks,
        delay_ms=delay,
        jumps=jump_count,
        jumps_accepted=escaped,
        fix_rejections=rejected,
        heading_rejections=heading_rejections,
        metrics={
            name: dict(
                p95_m=float(np.percentile(err, 95, axis=0)[0]),
                p95_rad=float(np.percentile(err, 95, axis=0)[1]),
                rmse_m=float(np.sqrt(np.mean(np.square(np.asarray(err)[:, 0])))),
            )
            for name, err in errors.items()
        },
    )
