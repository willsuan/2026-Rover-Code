"""Cross-check the ground hypothesis with simultaneous left and right pixels.

Endpoint plane fits can reflect slope or loading. They neither observe yaw
about gravity nor identify a new calibration. An alternative projection below
exists for exactly one displacement hypothesis and is never written back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np

from ground_motion import rig_check as rig
from stereo_quality.data import Images
from .. import profile
from . import metric, spectrum


def recover(mount, plane, up):
    """A pitch, roll and height hypothesis assuming a fixed reference plane and yaw."""
    coeff = np.asarray(plane, float)
    scale = float(np.linalg.norm(coeff))
    if not 0.1 < scale < 100:
        raise rig.Insufficient("stereo scale")
    c = mount.calibration
    a = mount.body_from_optical
    vertical = -(a[:3, :3] @ coeff) / scale
    x, y, z = vertical
    ux, uy, uz = up
    p = y * y + z * z - uy * uy
    if p <= 0.2 or z <= 0.55 or uz <= 0.55:
        raise rig.Insufficient("plane tilt")
    roll = math.atan2(y, z) - math.atan2(uy, math.sqrt(p))
    pitch = math.atan2(ux, uz) - math.atan2(x, math.sqrt(p))
    depth = c.f_px * c.baseline_m / scale
    height = (depth - rig.Assumption().body_height - up @ a[:3, 3]) / uz
    return np.array([roll, pitch, height])


def adjusted(mount, changes):
    roll, pitch, height = changes
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    transform = mount.body_from_optical.copy()
    transform[:3, :3] = (
        np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])
        @ transform[:3, :3]
    )
    transform[2, 3] += height
    return replace(mount, body_from_optical=transform)


@dataclass(frozen=True)
class Alternative:
    status: str
    delta: np.ndarray
    spread: np.ndarray
    match: metric.Registration | None

    @property
    def changed(self):
        return self.status == "offset"


def hypothesis(data):
    data.check()
    mount = profile.load()[1]
    offsets = []
    for eyes, orientation in zip(data.pixels, data.rotations, strict=True):
        up = orientation[2]
        if (rig.grid()[2] @ rig.nominal(up)).min() < 1.0:
            return Alternative("unknown", np.zeros(3), np.zeros(3), None)
        value = rig.observe(Images(mount.calibration, *eyes), up, "tiled")
        if value.plane is None or abs(value.vertical_px) > 0.25:
            return Alternative("unknown", np.zeros(3), np.zeros(3), None)
        try:
            offsets.append(recover(mount, value.plane, up))
        except rig.Insufficient:
            return Alternative("unknown", np.zeros(3), np.zeros(3), None)
    delta = np.mean(offsets, axis=0)
    spread = np.abs(offsets[0] - offsets[1])
    if np.any(spread > [0.018, 0.018, 0.02]) or np.any(abs(delta) > [0.09, 0.09, 0.09]):
        return Alternative("discordant", delta, spread, None)
    if np.all(abs(delta) < [0.016, 0.016, 0.022]):
        return Alternative("close", delta, spread, None)
    grids = metric.grids(data, mount=adjusted(mount, delta))
    return Alternative("offset", delta, spread, spectrum.match(grids))
