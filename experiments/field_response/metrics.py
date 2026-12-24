"""Local errors against the recorded pose. No data fitting or drive access."""

from __future__ import annotations

import numpy as np
from .data import check_array, wrap, STEPS, DT, ROWS

NAMES = ("endpoint_m", "angle_rad", "path_m", "normalized")


def samples(robot, actual, proposed):
    n = len(actual)
    check_array(actual, (n, STEPS, 3))
    check_array(proposed, actual.shape)
    error = proposed - actual
    pos = np.linalg.norm(error[..., :2], axis=2)
    yaw = np.abs(wrap(error[:, -1, 2]))
    combined = np.hypot(pos[:, -1], robot.width * yaw / 2) / (robot.speed * STEPS * DT)
    return np.column_stack([pos[:, -1], yaw, pos.mean(1), combined])


def score(panel, answer):
    errors = samples(panel.request.robot, panel.target, answer)
    return float(errors[:, -1].mean())


def summarize(values):
    if (
        values.ndim != 2
        or values.shape[1] != len(NAMES)
        or not len(values)
        or len(values) % ROWS
    ):
        raise ValueError("metrics require complete intervals")

    def group(rows):
        def stats(a):
            return dict(
                mean=float(a.mean()),
                median=float(np.median(a)),
                p95=float(np.percentile(a, 95)),
                maximum=float(a.max()),
            )

        return dict(n=len(rows), **{k: stats(rows[:, j]) for j, k in enumerate(NAMES)})

    selected = np.arange(len(values)) % ROWS == 0
    return dict(
        all=group(values),
        transition=group(values[selected]),
        steady=group(values[~selected]),
    )
