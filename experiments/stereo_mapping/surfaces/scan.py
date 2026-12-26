"""Separate measured-map evidence, view queries and independent label rendering."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import math

import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert, transform
from .. import cloud, collect, memory, quarry
from . import COUNT, FEATURES, QUERIES


@dataclass(frozen=True)
class Surface:
    points: np.ndarray
    features: np.ndarray
    color: np.ndarray | None


@dataclass(frozen=True)
class Reference:
    poses: np.ndarray
    disparity: np.ndarray | None


@dataclass(frozen=True)
class Query:
    index: int
    offset: float
    pose: np.ndarray
    camera_from_map: np.ndarray


@dataclass(frozen=True)
class Projection:
    winner: np.ndarray
    disparity: np.ndarray

    @property
    def support(self):
        return self.winner >= 0

    def image(self, values):
        shape = self.winner.shape + values.shape[1:]
        result = np.zeros(shape, values.dtype)
        mask = self.support
        result[mask] = values[self.winner[mask]]
        return result


def calibration(camera):
    if camera.offset_px != 0:
        raise ValueError("rectification with shared principal points required")
    return np.array(
        [camera.f_px, camera.cx_px, camera.cy_px, camera.baseline_m * camera.f_px],
        np.float32,
    )


def transforms(values):
    return np.ascontiguousarray(np.asarray(values)[:, :3], np.float32)


def observations(stream, count, *, labels, color):
    """Keep simulator truth apart from the measurements used by the map."""
    for i, (_, _, pair, reference) in enumerate(islice(stream, count)):
        yield (
            i,
            pair,
            reference.rgb if color else None,
            reference.pose,
            ((reference.left_d, reference.right_d) if labels else None),
        )


def reconstruct(seed, *, labels, count=COUNT, color=False):
    """Rebuild the original retrospective cloud. Abort on any tracking loss."""
    import _surface_checks as native

    cv.setRNGSeed(collect.SEED)
    camera = quarry.CAMERA
    if not 2 <= count <= 84:
        raise ValueError("invalid reconstruction length")
    shape = (count, *camera.shape)
    d = np.empty(shape, np.float32)
    weight = np.empty(shape, np.float32)
    gray = np.empty(shape, np.uint8)
    truth = np.empty((count, 2, *camera.shape), np.float32) if labels else None
    poses = []
    measured_poses = []
    samples = []
    state = np.eye(4)
    history = None
    stream = observations(quarry.frames(seed), count, labels=labels, color=color)
    for index, pair, display, pose, reference in stream:
        step = None if history is None else memory.predict(history, pair.left)
        if step is not None:
            state = state @ invert(step.pose.current_from_previous)
        history = memory.update(pair, step)
        d[index] = history.measured.d
        weight[index] = history.measured.weight
        gray[index] = pair.left
        samples.append(
            cloud.samples(
                camera,
                pair.left,
                history.measured,
                history.fused,
                state,
                index,
                display,
            )
        )
        measured_poses.append(invert(state))
        poses.append(pose)
        if truth is not None:
            truth[index] = reference
    if len(poses) != count:
        raise ValueError("incomplete camera stream")
    merged = cloud.merge(samples)
    del samples
    if not len(merged):
        raise ValueError("empty surface")
    n = len(cloud.COLUMNS)
    points = np.ascontiguousarray(merged[:, :n])
    rgb = np.rint(merged[:, n:]).clip(0, 255).astype(np.uint8) if color else None
    features = native.evidence(
        points, transforms(measured_poses), calibration(camera), d, weight, gray
    )
    if (
        features.shape != (len(points), len(FEATURES))
        or not np.isfinite(features).all()
    ):
        raise ValueError("surface evidence")
    return Surface(points, features, rgb), Reference(np.stack(poses), truth)


def requested(poses):
    for j, index in enumerate(QUERIES):
        offset = 1.12 if j % 2 else -0.92
        yaw = -math.atan2(offset, 7.0)
        c, s = math.cos(yaw), math.sin(yaw)
        mount = transform(
            np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), [offset, -0.14, 0]
        )
        pose = poses[index] @ mount
        yield Query(index, offset, pose, invert(pose) @ poses[0])


def render(surface, camera_from_map, camera=quarry.CAMERA):
    import _surface_checks as native

    index, d = native.raster(
        surface.points,
        transforms([camera_from_map]),
        calibration(camera),
        *camera.shape,
    )
    if not np.array_equal(index >= 0, d > 0) or not np.isfinite(d).all():
        raise ValueError("invalid surface support")
    return Projection(index, d)


def unseen(current, reference, target_pose, camera=quarry.CAMERA):
    """Run only after prediction, using both eyes at every source instant."""
    import _surface_checks as native

    if reference.disparity is None:
        raise ValueError("source references required")
    matrices = transforms([invert(pose) @ target_pose for pose in reference.poses])
    return native.unseen(
        np.ascontiguousarray(current, np.float32),
        reference.disparity,
        matrices,
        calibration(camera),
    ).astype(bool)
