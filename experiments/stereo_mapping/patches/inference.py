"""Generate all common projected estimates before admitting current stereo labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import geometry, quality, rays
from ..cpu import predict


@dataclass(frozen=True)
class Common:
    indices: np.ndarray
    data: np.ndarray
    single: np.ndarray


@dataclass(frozen=True)
class Output:
    frame: predict.Output
    indices: np.ndarray
    disparities: dict
    ranking: dict
    elapsed: dict


def common(engine, history, left, step):
    """Support needs both a projected depth and an in-bounds current-left sample."""
    camera = history.pair.camera
    transform = step.pose.current_from_previous
    one = engine.project(
        camera, history.measured, geometry.right_from_left(camera) @ transform
    )
    features = engine.describe(history.pair, left, step.right_prior, transform)
    x = (features.indices % camera.width).astype(np.float32)
    d = one.d.ravel()[features.indices]
    keep = (d > 0) & (x + d < camera.width - 1)
    return Common(features.indices[keep], features.data[keep], d[keep])


def intersect(indices, labels):
    """Return paired positions in the sorted projected rays and the sparse labels."""
    positions = np.searchsorted(indices, labels.indices)
    valid = np.flatnonzero(positions < len(indices))
    keep = valid[indices[positions[valid]] == labels.indices[valid]]
    return positions[keep], keep


def forecast(engine, models, history, left):
    frame = engine.predict(history, left)
    start = predict.timestamp()
    samples = common(engine, history, left, frame.step)
    sites = predict.timestamp()
    patch = models["patch"].predict(samples.data)
    finish = predict.timestamp()
    procedural = models["procedural"].predict(samples.data)
    disparities = dict(
        single=samples.single,
        fused=samples.data[:, quality.D],
        **models["controls"].predict(samples.data),
        procedural=procedural.disparity,
        patch=patch.disparity,
    )
    ranking = dict(
        weight=samples.data[:, rays.INPUT.index("support")],
        texture=samples.data[:, rays.INPUT.index("texture")],
        brightness=-frame.scale.ravel()[samples.indices],
        procedural=procedural.probability,
        patch=patch.probability,
    )
    elapsed = dict(
        base=frame.elapsed["prediction"],
        common=predict.duration(start, sites),
        learned=predict.duration(sites, finish),
    )
    return Output(frame, samples.indices, disparities, ranking, elapsed)
