"""Tiled stereo plane comparison for the fixed, synthetic 192 x 120 rig."""

from __future__ import annotations

import cv2
import numpy as np
from ground_motion import rig_check as rig
from .. import profile
from . import alignment


def fit(eyes, start):
    from _ground_alignment import plane_maps, plane_step

    q = np.r_[start, 0.0, 1.0, 0.0]
    ridge = np.eye(6) * 1e-5
    for sigma, scale, steps in ((1.4, 7.0, 4), (0.7, 3.0, 5)):
        a, b = (rig.channels(eye, sigma) for eye in eyes)
        for j in range(steps):
            try:
                u, v = plane_maps(q)
            except ValueError as exc:
                raise rig.Insufficient(str(exc)) from exc
            left = cv2.remap(a, u, None, cv2.INTER_LINEAR)
            right = cv2.remap(b, v, None, cv2.INTER_LINEAR)
            matrix, rhs, texture, sd, median, mean = plane_step(
                q,
                left,
                right,
                scale,
                j >= 2 or sigma < 1.0,
                sigma < 1.0 and j == steps - 1,
            )
            q -= 0.85 * np.linalg.solve(matrix + ridge, rhs)
            if (
                not np.isfinite(q).all()
                or abs(q[3]) > 2.5
                or not 0.45 < q[4] < 1.8
                or abs(q[5]) > 45
            ):
                raise rig.Insufficient("brightness or alignment")
    if min(np.linalg.eigvalsh(texture)) < 1.15**2 or sd < 7.0:
        raise rig.Insufficient("weak texture")
    if median > 0.19 * sd or mean < 0.22:
        raise rig.Insufficient("poor correspondence")
    return q[:3], float(q[3])


def single(eyes, orientation):
    mount = profile.load()[1]
    c = mount.calibration
    if (
        (c.shape, c.f_px, c.cx_px, c.cy_px, c.offset_px)
        != ((120, 192), 109.0, 95.25, 59.25, 0.0)
        or rig.ROWS != slice(22, 78)
        or rig.COLS != slice(18, 174)
        or type(eyes) is not np.ndarray
        or eyes.dtype != np.uint8
        or eyes.shape != (2, 120, 192)
    ):
        raise ValueError("incompatible stereo fit")
    up = orientation[2]
    start = rig.nominal(up)
    rays = rig.grid()[2]
    if (rays @ start).min() < 1.0:
        return None
    try:
        plane, vertical = fit(eyes, start)
        if (rays @ plane).min() < 0.5 or abs(vertical) > 0.25:
            return None
        return alignment.recover(mount, plane, up)
    except rig.Insufficient:
        return None
