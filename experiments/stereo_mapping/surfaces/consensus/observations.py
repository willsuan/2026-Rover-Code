"""Retain per-source stereo surfels as well as the original coarser display map."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert
from ... import cloud, collect, memory, quarry
from .. import scan


@dataclass(frozen=True)
class Maps:
    coarse: scan.Surface
    sources: list[np.ndarray]
    color: list[np.ndarray] | None


def reconstruct(seed, count, *, color=False):
    """The map observes measured stereo and estimated poses only."""
    cv.setRNGSeed(collect.SEED)
    camera = quarry.CAMERA
    prior = None
    state = np.eye(4)
    sources, colors, poses = [], [], []
    for index, _, pair, reference in quarry.frames(seed):
        step = None if prior is None else memory.predict(prior, pair.left)
        if step is not None:
            state = state @ invert(step.pose.current_from_previous)
        prior = memory.update(pair, step)
        samples = cloud.samples(
            camera,
            pair.left,
            prior.measured,
            prior.fused,
            state,
            index,
            reference.rgb if color else None,
        )
        sources.append(np.ascontiguousarray(samples[:, : len(cloud.COLUMNS)]))
        if color:
            colors.append(samples[:, len(cloud.COLUMNS) :].astype(np.uint8))
        poses.append(reference.pose)
        if len(poses) == count:
            break
    if len(poses) != count:
        raise ValueError("incomplete source map")
    merged = cloud.merge(sources)
    coarse = scan.Surface(merged, np.empty((len(merged), 0), np.float32), None)
    return Maps(coarse, sources, colors if color else None), np.stack(poses)
