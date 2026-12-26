"""Forward-only image formation, with support separate from display completion."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import filter, geometry as g, memory, rays


METHODS = (
    "carry",
    "left",
    "single",
    "fused",
    "right_warp",
    *filter.KINDS,
    "single_filtered",
)


@dataclass(frozen=True)
class Render:
    step: memory.Prediction
    single: g.Depth
    images: dict[str, np.ndarray]
    seen: np.ndarray
    seen_single: np.ndarray
    scale: dict[str, np.ndarray]
    elapsed_ms: dict[str, float]


def image_like(fallback, indices, values):
    canvas = fallback.astype(np.float32, order="C")
    canvas.ravel()[indices] = values
    return canvas


def form(history, left, models):
    """One complete causal prediction, followed by the other comparisons."""
    previous = history.pair
    start = perf_counter()
    step = memory.predict(history, left)
    t1 = perf_counter()
    transform = step.pose.current_from_previous
    rich = rays.describe(previous, left, step.right_prior, transform)
    t2 = perf_counter()
    prediction = models["temporal"].predict(rich.data)
    idx = rich.indices
    zero = np.zeros_like(left)
    scale = {"temporal": image_like(zero, idx, prediction.scale)}
    images = {"temporal": image_like(previous.right, idx, prediction.intensity)}
    seen = scale["temporal"] > 0
    t3 = perf_counter()
    elapsed = dict(
        motion_and_projection=1000 * (t1 - start),
        features=1000 * (t2 - t1),
        filter=1000 * (t3 - t2),
        prediction=1000 * (t3 - start),
    )
    images["left"] = left.astype(np.float32)
    images["carry"] = previous.right.astype(np.float32)
    images["fused"] = image_like(previous.right, idx, rich.data[:, 0])
    # Warp the old right picture at the same projected depth. If that lookup
    # fails, keep the freshly sampled current-left intensity.
    warped = rich.data[:, 0] + rich.data[:, rays.INPUT.index("last_right")]
    images["right_warp"] = image_like(previous.right, idx, warped)
    scale["texture"] = image_like(zero, idx, rich.data[:, rays.LOCAL.index("texture")])
    scale["geometry"] = -step.right_prior.weight
    for kind in ("linear", "patch"):
        result = models[kind].predict(rich.data)
        images[kind] = image_like(previous.right, idx, result.intensity)
        scale[kind] = image_like(zero, idx, result.scale)
    del rich
    single = memory.single(history, step.pose)
    simple = rays.describe(previous, left, single, transform)
    one = models["temporal"].predict(simple.data)
    images["single"] = image_like(previous.right, simple.indices, simple.data[:, 0])
    images["single_filtered"] = image_like(
        previous.right, simple.indices, one.intensity
    )
    seen_single = np.zeros_like(seen)
    seen_single.ravel()[simple.indices] = True
    return Render(step, single, images, seen, seen_single, scale, elapsed)
