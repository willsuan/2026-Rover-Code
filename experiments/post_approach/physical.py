"""Independent, sampled distance from the simulated mechanism to a post axis.

A point is compared to the horizontal projection of every moving solid.
Neither the nominal planning footprint nor the proposed route is an input.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import cv2 as cv
import mujoco as mj
import numpy as np

from rover_dynamics.scene import compile_scene

G = mj.mjtGeom
CORNERS = np.array(list(product((-1.0, 1.0), repeat=3)))
N = 128
ANGLE = np.arange(N) * (math.tau / N)
RIM = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
# Local coordinates are small. Quantize the hull relative to the post, with
# a further 2 micrometre allowance for single precision in OpenCV.
EPS_M = 2.0e-6


def polygon(vertices):
    hull = cv.convexHull(np.ascontiguousarray(vertices, np.float32))
    return max(0.0, -cv.pointPolygonTest(hull, (0.0, 0.0), True))


def segment(center, vector):
    """Distance to an oriented segment from center - vector to center + vector."""
    length2 = vector @ vector
    if length2 <= 1.0e-24:
        return math.hypot(*center)
    t = min(1.0, max(-1.0, -(center @ vector) / length2))
    return math.hypot(*(center + t * vector))


def projected(kind, size, center, axes):
    """Return an interval containing the horizontal distance to a solid."""
    if kind == G.mjGEOM_SPHERE:
        d = max(0.0, math.hypot(*center) - size[0])
        return d, d
    if kind == G.mjGEOM_CAPSULE:
        d = max(0.0, segment(center, axes[:, 2] * size[1]) - size[0])
        return d, d
    if kind == G.mjGEOM_BOX:
        d = polygon((CORNERS * size) @ axes.T + center)
        return max(0.0, d - EPS_M), d + EPS_M
    if kind == G.mjGEOM_CYLINDER:
        radius, length = size[:2]
        side = axes[:, 2] * length
        circle = RIM @ (radius * axes[:, :2].T) + center
        # The two inscribed polygons span a subset. Projection cannot
        # increase the discarded radial sagitta, even for a tilted axle.
        d = polygon(np.concatenate((circle + side, circle - side)))
        return max(0.0, d - radius * (1.0 - math.cos(math.pi / N)) - EPS_M), d + EPS_M
    raise ValueError("unsupported mobile geometry")


@dataclass(frozen=True)
class Gap:
    lo_m: float
    hi_m: float
    tick: int
    part: str


def closest(xy, rotation, ids, model, *, final=False):
    """Use circumspheres to avoid exact tests for provably distant shapes."""
    low = np.maximum(np.hypot(xy[:, :, 0], xy[:, :, 1]) - model.geom_rbound[ids], 0.0)
    if final:
        low[:-1, :] = np.inf
    lo = hi = np.inf
    witness = None
    for index in np.argsort(low.ravel(), kind="stable"):
        t, k = divmod(int(index), len(ids))
        if low[t, k] >= hi:
            break
        geom = ids[k]
        a, b = projected(
            model.geom_type[geom], model.geom_size[geom], xy[t, k], rotation[t, k]
        )
        lo = min(lo, a)
        if b < hi:
            hi = b
            name = model.geom(geom).name or model.body(model.geom_bodyid[geom]).name
            witness = t, name
    if witness is None or not (0.0 <= lo <= hi):
        raise ValueError("missing geometry")
    return Gap(float(lo), float(hi), *witness)


@dataclass(frozen=True)
class Measurement:
    final: Gap
    minimum: Gap


def measure(scene, qpos, post):
    """Reconstruct articulated positions from a sequence of saved configurations."""
    qpos = np.asarray(qpos)
    post = np.asarray(post)
    if (
        qpos.ndim != 2
        or qpos.shape[1] != 17
        or not 1 <= len(qpos) <= 10000
        or post.shape != (2,)
        or not np.isfinite(qpos).all()
        or not np.isfinite(post).all()
        or np.max(abs(qpos[:, :2] - post)) > 10.0
        or np.max(abs(np.linalg.norm(qpos[:, 3:7], axis=1) - 1.0)) > 1.0e-6
    ):
        raise ValueError("physical scoring frame")
    m = compile_scene(scene)
    d = mj.MjData(m)
    ids = np.flatnonzero(m.geom_bodyid != 0)
    xy = np.empty((len(qpos), len(ids), 2))
    rot = np.empty((len(qpos), len(ids), 2, 3))
    for k, row in enumerate(qpos):
        d.qpos[:] = row
        mj.mj_fwdPosition(m, d)
        xy[k] = d.geom_xpos[ids, :2] - post
        rot[k] = d.geom_xmat[ids, :6].reshape(-1, 2, 3)
    return Measurement(closest(xy, rot, ids, m, final=True), closest(xy, rot, ids, m))
