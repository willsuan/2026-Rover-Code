"""Build a registration query without scene state, truth or camera noise."""

from __future__ import annotations
import math
import numpy as np

from rover_replay import local_motion as L
from .. import imu
from .metric import Exposure, relative


def query(index, commands, up, gyro, images):
    """Reproduce the no-encoder fallback on the blind part of a drive."""
    if (
        type(index) is not np.ndarray
        or index.shape != (2,)
        or index.dtype.kind not in "iu"
    ):
        raise ValueError("missing exposure indices")
    start, end = map(int, index)
    if (
        not 0 <= start < end <= L.MAX_BLOCKS
        or not 2 <= end - start <= 13
        or commands.shape != (5 * end, 2)
        or commands.dtype.kind != "f"
        or not np.isfinite(commands).all()
        or np.max(np.abs(commands)) > 1.20001
        or gyro.shape != (5 * end + 1, 3)
    ):
        raise ValueError("gap prefix")

    reader = L.Reader("none")
    attitude = imu.Attitude(up)
    pose = np.zeros(3)
    for j in range(end):
        k = 5 * j
        delta = attitude.advance(gyro[k : k + 6])
        rates = commands[k : k + 5].mean(0).astype("f4")
        local = reader.feed(
            tuple(map(float, rates)), (), float(np.float32(delta.angle / 0.1))
        )
        if j < start:
            continue
        if j == start:
            first = delta.horizontal_from_previous
            last = first
        last = last @ delta.previous_from_current
        # The optical reader stores all expert velocities in single precision.
        vx, vy = map(float, np.float32([local.forward, local.lateral]))
        turn = 0.1 * local.turn
        heading = pose[2] + 0.5 * turn
        c, s = math.cos(heading), math.sin(heading)
        pose += np.array([0.1 * (c * vx - s * vy), 0.1 * (s * vx + c * vy), turn])
    result = Exposure(
        images, np.stack([first, last]), relative(np.zeros(3), pose), end - start
    )
    result.check()
    return result


def from_record(index, commands, up, gyro, images):
    n = 5 * int(index[1])
    return query(index, commands[:n], up, gyro[: n + 1], images)
