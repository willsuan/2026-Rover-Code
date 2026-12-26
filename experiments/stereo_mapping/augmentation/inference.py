"""Produce every learned estimate from history and a single new left image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stereo_odometry import motion
from .. import filter, memory, quality, rays, render
from . import ARMS, Timer


@dataclass(frozen=True)
class Model:
    appearance: filter.Model
    geometry: quality.Model


@dataclass(frozen=True)
class Observed:
    step: memory.Prediction | None
    features: rays.Rays | None
    refusal: str | None


def observe(history, left):
    try:
        step = memory.predict(history, left)
    except motion.Lost as error:
        return Observed(None, None, str(error))
    features = rays.describe(
        history.pair, left, step.right_prior, step.pose.current_from_previous
    )
    if not len(features.indices):
        return Observed(None, None, "empty_projection")
    return Observed(step, features, None)


@dataclass(frozen=True)
class Estimate:
    image: np.ndarray
    scale: np.ndarray
    geometry: quality.Estimate


@dataclass(frozen=True)
class Comparison:
    observation: Observed
    estimates: dict[str, Estimate]
    baseline: np.ndarray
    timing: dict


def predict(history, left, models, ordinal):
    """One shared map and ray sweep. Rotate which fitted arm runs first."""
    start = Timer.start()
    observed = observe(history, left)
    previous = history.pair.right
    if observed.refusal is not None:
        return Comparison(
            observed, {}, previous.astype(np.float32), dict(shared=start.milliseconds())
        )
    data = observed.features.data
    ids = observed.features.indices
    baseline = render.image_like(previous, ids, data[:, 0])
    timing = dict(shared=start.milliseconds())
    estimates = {}
    shift = ordinal % len(ARMS)
    for arm in ARMS[shift:] + ARMS[:shift]:
        model = models[arm]
        start = Timer.start()
        appearance = model.appearance.predict(data)
        image = render.image_like(previous, ids, appearance.intensity)
        timing[arm + "_image"] = start.milliseconds()
        start = Timer.start()
        geometry = model.geometry.predict(data)
        timing[arm + "_geometry"] = start.milliseconds()
        estimates[arm] = Estimate(image, appearance.scale, geometry)
    return Comparison(observed, estimates, baseline, timing)
