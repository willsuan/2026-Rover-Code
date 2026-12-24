"""Clamped lateral alternatives with a finite wheel-speed time budget."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from trajectory_study.route import Route, Target, local, MOVING, FUTURE, DT, INTERVALS

SAMPLES = 97
EFFECTIVE_HALF_TRACK = 1.025  # shared baseline tracking hypothesis, in metres


@lru_cache(maxsize=1)
def basis():
    """Cubic interpolant through three offsets, zero value and slope at ends."""
    nodes = np.zeros((5, 3))
    nodes[1:4] = np.eye(3)
    # In units of one node spacing the interior slopes solve
    # m[i-1] + 4 m[i] + m[i+1] = 3 (y[i+1] - y[i-1]).
    matrix = np.array([[4, 1, 0], [1, 4, 1], [0, 1, 4]], float)
    slopes = np.zeros_like(nodes)
    slopes[1:4] = np.linalg.solve(matrix, 3 * (nodes[2:] - nodes[:-2]))
    u = np.linspace(0.0, 1.0, SAMPLES)
    i = np.minimum(3, (4 * u).astype(int))
    t = (4 * u - i)[:, None]
    a, b = nodes[i], nodes[i + 1]
    p, q = slopes[i], slopes[i + 1]
    c = 3 * (b - a) - 2 * p - q
    d = 2 * (a - b) + p + q
    y = a + t * (p + t * (c + t * d))
    derivative = 4 * (p + t * (2 * c + t * (3 * d)))
    y[[0, -1]] = 0.0
    derivative[[0, -1]] = 0.0
    for v in (u, y, derivative):
        v.flags.writeable = False
    return u, y, derivative


@lru_cache(maxsize=1)
def candidates():
    """Stable centre-first order. Express shifts in metres from the requested path."""
    axis = np.arange(-6, 7, dtype=float) * 0.09
    table = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    table = table[np.argsort((table**2).sum(-1), kind="stable")]
    table.flags.writeable = False
    return table


@dataclass(frozen=True)
class Geometry:
    controls: np.ndarray
    path: np.ndarray
    steps: np.ndarray  # nominal absolute demand distance per interval, metres
    yaw_travel: np.ndarray

    @property
    def demand(self):
        return self.steps.sum(1)


def geometry(route: Route, controls=None, *, stride=1):
    controls = candidates() if controls is None else np.asarray(controls)
    if (
        controls.ndim != 2
        or controls.shape[1] != 3
        or not 1 <= len(controls) <= 8192
        or not np.isfinite(controls).all()
        or np.max(abs(controls)) > 1
    ):
        raise ValueError("route offsets")
    if type(stride) is not int or stride < 1 or (SAMPLES - 1) % stride:
        raise ValueError("subsampled route must include both endpoints")
    length = route.length
    u, base, slope = (values[::stride] for values in basis())
    q = u * np.pi
    y = 0.5 * route.offset * (1 - np.cos(q)) + route.bow * np.sin(q) ** 2
    dy = np.pi * (0.5 * route.offset * np.sin(q) + route.bow * np.sin(2 * q))
    y = y + controls @ base.T
    theta = np.arctan((dy + controls @ slope.T) / length)
    theta[:, [0, -1]] = 0.0
    path = np.stack((np.broadcast_to(length * u, y.shape), y, theta), axis=2)
    steps = np.diff(path, axis=1)
    distance = np.hypot(steps[:, :, 0], steps[:, :, 1])
    turning = abs(steps[:, :, 2])
    return Geometry(
        controls, path, distance + EFFECTIVE_HALF_TRACK * turning, turning.sum(axis=1)
    )


@dataclass(frozen=True)
class Scheduled:
    """72 interval poses and speeds. The target remains fixed beyond the end."""

    poses: np.ndarray
    feedforward: np.ndarray

    def __post_init__(self):
        if (
            self.poses.shape != (MOVING + 1, 3)
            or self.feedforward.shape != (MOVING, 2)
            or not np.isfinite(self.poses).all()
            or not np.isfinite(self.feedforward).all()
            or np.any(np.diff(self.poses[:, 0]) <= 0)
            or np.any(abs(self.poses[:, 2]) > 1.5)
        ):
            raise ValueError("scheduled path")

    def target(self, at, origin):
        if type(at) is not int or not 0 <= at < MOVING or at % INTERVALS:
            raise ValueError("invalid approach time")
        k = at + np.arange(FUTURE + 1)
        positions = self.poses[np.minimum(k, MOVING)]
        rates = np.zeros((FUTURE, 2))
        n = min(FUTURE, MOVING - at)
        rates[:n] = self.feedforward[at : at + n]
        return Target(at, local(positions, origin), rates)


def ramp(taper):
    if type(taper) is not int or not 3 <= taper <= 18:
        raise ValueError("motion taper")
    idx = np.arange(MOVING) + 0.5
    speed = np.minimum(1, np.minimum(idx, MOVING - idx) / taper)
    return np.sin(0.5 * np.pi * speed) ** 2


def schedule(curves, index, *, taper=10):
    if curves.path.shape[1] != SAMPLES:
        raise ValueError("schedule requires full curve")
    if type(index) is not int or not 0 <= index < len(curves.path):
        raise ValueError("path index")
    path = curves.path[index]
    values = np.r_[0.0, np.cumsum(curves.steps[index])]
    if not np.all(np.diff(values) > 0):
        raise ValueError("stationary curve samples")
    ratio = np.r_[0.0, np.cumsum(ramp(taper))]
    query = values[-1] * (ratio / ratio[-1])
    poses = np.stack([np.interp(query, values, row) for row in path.T], axis=-1)
    steps = np.diff(poses, axis=0)
    velocity = np.column_stack((np.hypot(steps[:, 0], steps[:, 1]), steps[:, 2])) / DT
    return Scheduled(poses, velocity)


def attainable(route, budget):
    """Prune at 13 stations by triangle inequalities in distance and yaw.

    A subsequence of the exact sampled path has no more translation or
    total turn than the full sequence. Re-evaluate every survivor at the
    full 97 stations before scoring, retaining index zero for diagnosis.
    """
    rough = geometry(route, stride=8)
    keep = rough.demand <= budget + 1e-9
    keep[0] = True
    return geometry(route, rough.controls[keep])
