"""Build one completed measured map and keep simulator labels strictly separate."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert
from ... import cloud, collect, memory, quarry
from .. import FEATURES, scan
from ..consensus import COUNT, observations


@dataclass(frozen=True)
class Survey:
    maps: observations.Maps
    measured_from_map: np.ndarray
    depth: np.ndarray
    weight: np.ndarray
    prior: np.ndarray


def reconstruct(seed, prior_model, *, labels=False, count=COUNT):
    import _surface_checks as checks

    if not 2 <= count <= 84:
        raise ValueError("invalid source length")
    cv.setRNGSeed(collect.SEED)
    camera = quarry.CAMERA
    shape = (count, *camera.shape)
    depth, weight = (np.empty(shape, np.float32) for _ in range(2))
    gray = np.empty(shape, np.uint8)
    targets = np.empty((count, 2, *camera.shape), np.float32) if labels else None
    history = None
    state = np.eye(4)
    poses, estimates, sources = [], [], []
    for index, pair, _, pose, truth in scan.observations(
        quarry.frames(seed), count, labels=labels, color=False
    ):
        step = None if history is None else memory.predict(history, pair.left)
        if step is not None:
            state = state @ invert(step.pose.current_from_previous)
        history = memory.update(pair, step)
        sources.append(
            cloud.samples(
                camera, pair.left, history.measured, history.fused, state, index
            )
        )
        poses.append(pose)
        estimates.append(invert(state))
        depth[index] = history.measured.d
        weight[index] = history.measured.weight
        gray[index] = pair.left
        if labels:
            targets[index] = truth
    if len(sources) != count:
        raise ValueError("incomplete source sequence")
    measured = np.stack(estimates)
    points = cloud.merge(sources)
    evidence = checks.evidence(
        points, scan.transforms(measured), scan.calibration(camera), depth, weight, gray
    )
    if (
        evidence.shape != (len(points), len(FEATURES))
        or not np.isfinite(evidence).all()
    ):
        raise ValueError("invalid source evidence")
    coarse = scan.Surface(points, evidence, None)
    maps = observations.Maps(coarse, sources, None)
    return Survey(
        maps, measured, depth, weight, prior_model.predict(evidence)
    ), scan.Reference(np.stack(poses), targets)
