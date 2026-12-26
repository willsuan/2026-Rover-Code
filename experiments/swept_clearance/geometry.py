"""Statically articulated nominal rover in the startup camera's ground frame."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from rover_dynamics.snapshot import read, WHEEL_BODIES


@lru_cache(maxsize=1)
def body():
    """Use nominal link lengths and neutral joint offsets from the snapshot.

    As in the simulation, the links stop at the suspension's lateral
    coordinate. The axle's lateral offset applies only to the tire. Model
    the loaded wheel centers on level terrain at 5 mm below tire radius.
    """
    source = read()
    links = source["links"]
    spec = source["wheel"]
    radius = spec["radius"]

    def position(name):
        if name == "base_link":
            return np.array([0.0, 0.0, 0.415])
        info = links[name]
        pos = position(info["parent"]) + info["xyz"]
        if name in WHEEL_BODIES:
            pos[2] = radius - 0.005
        return pos

    hubs = np.array([position(k)[:2] for k in WHEEL_BODIES])
    shafts = []
    for name, info in links.items():
        parent = info.get("parent")
        if parent is None or parent == "base_link":
            continue
        lo, hi = position(name), position(parent)
        if name in WHEEL_BODIES:
            lo[1] = hi[1]
        shafts.append(np.r_[lo, hi])
    shafts = np.stack(shafts)
    shafts.flags.writeable = hubs.flags.writeable = False
    return shafts, hubs, 0.025, radius, spec["width"] / 2


def clearance(poses, boxes, *, tips=False):
    """Return minimum sampled capsule gap and tire separation per obstacle.

    Input poses are x, y and heading in the parked body frame. Boxes are
    xmin, ymin, xmax, ymax and height on the fitted plane, also in metres.
    """
    from _swept_clearance import sweep

    shafts, *other = body()
    if tips:
        shafts = np.tile(shafts[:, :3], (1, 2))
    return sweep(
        np.ascontiguousarray(poses, dtype=np.float64),
        np.ascontiguousarray(boxes, dtype=np.float64),
        shafts,
        *other,
    )


def sampling_allowance(poses):
    """Conservative nearest-sample travel for linearly interpolated poses.

    Between two samples a body point moves at most the translation plus
    the yaw change times its radial extent. The nearer sample is at most
    half a segment away. This bound covers sampling only, including the
    numerical error of segment minimization. Tire overlap is not a depth.
    """
    shafts, hubs, r, length, width = body()
    reach = max(
        np.linalg.norm(shafts.reshape(-1, 3)[:, :2], axis=1).max() + r,
        np.linalg.norm(abs(hubs) + [length, width], axis=1).max(),
    )
    steps = np.diff(poses, axis=1)
    arc = np.linalg.norm(steps[:, :, :2], axis=2) + reach * abs(steps[:, :, 2])
    return 0.5 * arc.max(axis=1, initial=0.0) + 1.0e-7
