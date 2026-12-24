"""Optional point-sparse solver with the reference pose update and acceptance policy."""

from __future__ import annotations
import numpy as np
from .. import motion as M
from . import landmarks as L, bundle as B


def prepare(cam, obs):
    import _stereo_window as backend

    return backend.Problem(
        np.array(
            [cam.f_px, cam.cx_px, cam.cy_px, cam.offset_px, cam.baseline_m],
            dtype=np.float64,
        ),
        len(obs.poses),
        len(obs.points),
        np.ascontiguousarray(obs.camera, np.int64),
        np.ascontiguousarray(obs.point, np.int64),
        np.ascontiguousarray(obs.measurements, np.float64),
    )


def step(problem, poses, points, width, ratio):
    import _stereo_window as backend

    try:
        reduced = problem.reduce(poses, points, width, ratio)
        h, rhs = reduced.equations()
        if (
            not np.isfinite(h).all()
            or not np.isfinite(rhs).all()
            or np.any(h.diagonal() <= 0)
            or np.linalg.cond(h) > 1.0e11
        ):
            raise M.Lost("singular_camera")
        delta = np.linalg.solve(h + np.eye(len(h)) * 1.0e-8, rhs)
        if not np.isfinite(delta).all():
            raise M.Lost("nonfinite_step")
        return delta.reshape(-1, 6), reduced.recover(delta), reduced
    except backend.Lost as why:
        raise M.Lost(str(why)) from why
    except np.linalg.LinAlgError as why:
        raise M.Lost("singular_camera") from why


def solve(cam, pairs, *, ratio=1.0, iterations=6):
    if not 1 <= iterations <= 8 or not 0.1 <= ratio <= 10:
        raise ValueError("invalid solver configuration")
    obs = L.build(cam, pairs)
    problem = prepare(cam, obs)
    y, p = obs.poses.copy(), obs.points.copy()
    for i, width in enumerate(
        (2.0, 1.1, 0.75, 0.55, 0.5, 0.5, 0.5, 0.5)[:iterations], 1
    ):
        delta, change, reduced = step(problem, y, p, width, ratio)
        if i == 1:
            before = float(np.median(np.sqrt(reduced.squared_errors())))
        y = B.update(y, delta)
        length = np.linalg.norm(change, axis=1)
        limit = 0.25 * np.linalg.norm(p, axis=1)
        p += change * np.minimum(1.0, limit / np.maximum(length, 1.0e-12))[:, None]
        if width <= 0.5 and np.max(abs(delta)) < 1.0e-7:
            break
    expected = B.linearize(cam, y, p, obs)[0]
    after = float(
        np.median(np.linalg.norm((expected - obs.measurements)[:, :2], axis=1))
    )
    if not np.isfinite(after) or after > max(before + 0.05, 0.7):
        raise M.Lost("window_residual")
    for k, pair in enumerate(pairs):
        M.screen(cam, pair.tracks, y[k + 1] @ M.invert(y[k]), "window")
    return B.Solution(y, p, i, len(p), int(np.sum(obs.counts() >= 3)), before, after)
