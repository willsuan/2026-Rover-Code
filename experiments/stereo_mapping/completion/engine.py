"""An appearance layer alongside the frozen prediction and original support mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..cpu import predict
from . import bank


@dataclass(frozen=True)
class Display:
    base: predict.Output
    image: np.ndarray
    indices: np.ndarray
    border: np.ndarray
    estimates: dict
    scale: np.ndarray
    elapsed: dict


def forecast(engine, models, history, left):
    """Predict display intensity only. All geometry stays in the base result."""
    base = engine.predict(history, left)
    start = predict.timestamp()
    sites = bank.describe(history.pair, left, base.step)
    samples = predict.timestamp()
    adaptive = models["adaptive"].predict(sites.data)
    image = base.image.copy()
    image.ravel()[sites.indices] = adaptive.intensity
    end = predict.timestamp()
    elapsed = dict(
        base=base.elapsed["prediction"],
        proposal=predict.duration(start, samples),
        mixture=predict.duration(samples, end),
        completion=predict.duration(start, end),
    )

    # This set is the complement of the original transport mask. The older
    # right pixel must already occupy each of these locations exactly.
    supported = base.scale > 0
    if (
        not np.array_equal(np.flatnonzero(~supported), sites.indices)
        or not np.array_equal(image[supported], base.image[supported])
        or not np.array_equal(base.image.ravel()[sites.indices], sites.data[:, 0])
    ):
        raise ValueError("changed supported support or appearance")
    fixed = bank.controls(sites.data)
    global_estimate = models["global"].predict(sites.data)
    estimates = {
        **fixed,
        "global": global_estimate.intensity,
        "adaptive": adaptive.intensity,
    }
    return Display(
        base, image, sites.indices, sites.border, estimates, adaptive.scale, elapsed
    )
