"""Join the very same subpixel feature across adjacent sparse observations."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .. import motion as M


@dataclass(frozen=True)
class Landmarks:
    # Camera-from-window transforms. The first camera fixes the coordinate frame.
    poses: np.ndarray
    points: np.ndarray
    camera: np.ndarray
    point: np.ndarray
    measurements: np.ndarray

    def counts(self):
        return np.bincount(self.point, minlength=len(self.points))


def keys(points):
    # SIFT coordinates come from the same extraction on the shared image.
    # Require equality, not simply proximity or discretization to one pixel.
    p = np.ascontiguousarray(points, dtype="<f8")
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("invalid feature coordinates")
    k = p.view([("u", "<f8"), ("v", "<f8")]).ravel()
    if len(np.unique(k)) != len(k):
        raise ValueError("duplicate feature in one measurement")
    return k


def eligible(cam, pair):
    p = pair.pose
    if p is None:
        raise M.Lost("broken_chain")
    x = pair.tracks
    previous = M.points(cam, x)
    current = M.apply(M.invert(p), previous)
    visible = current[:, 2] > 0.25
    error = np.full(len(visible), np.inf)
    error[visible] = np.linalg.norm(
        M.project(cam, current[visible]) - x.next_left[visible], axis=1
    )
    use = visible & (error <= 2.5)
    y = x.subset(use)
    if len(y) < 12:
        raise M.Lost("insufficient_landmarks")
    return y, previous[use]


def build(cam, pairs):
    if not 1 <= len(pairs) <= 6:
        raise ValueError("stereo window length")
    poses = [np.eye(4)]
    points = []
    measurements = []
    earlier = None
    previous_keys = None
    previous_ids = None
    n = 0
    for j, pair in enumerate(pairs):
        if j and pair.index != pairs[j - 1].index + 1:
            raise M.Lost("broken_chain")
        y, q = eligible(cam, pair)
        ids = np.full(len(y), -1, dtype=int)
        left = keys(y.left)
        if j:
            _, before, now = np.intersect1d(
                previous_keys, left, assume_unique=True, return_indices=True
            )
            if not np.array_equal(earlier.next_left[before], y.left[now]):
                raise ValueError("inconsistent temporal matches")
            if not np.allclose(
                earlier.next_disparity[before], y.disparity[now], rtol=0, atol=1.0e-9
            ):
                raise ValueError("disparity changed at shared feature")
            ids[now] = previous_ids[before]
        new = ids < 0
        ids[new] = n + np.arange(new.sum())
        n += int(new.sum())
        points.append(M.apply(M.invert(poses[j]), q[new]))
        measurements.extend(
            [
                (j, ids[new], np.column_stack((y.left[new], y.disparity[new]))),
                (j + 1, ids, np.column_stack((y.next_left, y.next_disparity))),
            ]
        )
        previous_keys = keys(y.next_left)
        previous_ids = ids
        earlier = y
        poses.append(M.invert(pair.pose) @ poses[j])
    camera = np.concatenate([np.full(len(cols), i, int) for i, cols, _ in measurements])
    point = np.concatenate([cols for _, cols, _ in measurements])
    data = np.concatenate([z for _, _, z in measurements])
    if (
        len(np.unique(camera * n + point)) != len(camera)
        or not np.isfinite(data[:, :2]).all()
        or np.isinf(data[:, 2]).any()
    ):
        raise ValueError("ambiguous stereo observations")
    return Landmarks(np.stack(poses), np.concatenate(points), camera, point, data)
