"""Optional teacher forecasts for training a smaller, single-pass student."""

from dataclasses import replace

import numpy as np
import torch

from .dataset import Query
from .forecast import same_fit
from .learning import Batch, examples


def interpolate(q, rng):
    """Mix two nearby plans from a single training prefix, including their starts."""
    x = np.column_stack((q.initial, q.commands.mean(1)))
    if len(x) < 3:
        raise ValueError("insufficient plans")
    distances = np.square(x[:, None] - x[None]).sum(2)
    np.fill_diagonal(distances, np.inf)
    neighbours = np.argsort(distances, axis=1, kind="stable")[:, : min(len(x) - 1, 12)]
    i = neighbours[np.arange(len(x)), rng.integers(0, neighbours.shape[1], size=len(x))]
    frac = rng.uniform(0.15, 0.85, size=(len(x), 1))
    start = q.initial * (1 - frac) + q.initial[i] * frac
    f = frac[:, :, None]
    commands = q.commands * (1 - f) + q.commands[i] * f
    return Query(commands, start)


def student_examples(recipe, context, data, teacher, *, device):
    if not same_fit(context, teacher.context):
        raise ValueError("teacher and student calibration mismatch")
    rng = np.random.default_rng(recipe.seed + 4801)
    blended = {}
    auxiliary = []
    for name, d in data.items():
        forecast = teacher.predict(name, d.query)
        path = d.path.copy()
        path[:, 1:] += (forecast.path - path[:, 1:]) * recipe.imitate
        blended[name] = replace(d, path=path)
        if recipe.novel:
            query = interpolate(d.query, rng)
            prediction = teacher.predict(name, query)
            x = context[name].prepare(query)
            sd = prediction.members[:, :, -1].std(0)
            disagreement = (
                np.hypot(sd[:, 0], sd[:, 1]) / prediction.units[0]
                + sd[:, 2] / prediction.units[1]
            )
            weight = recipe.novel / (1 + 8 * disagreement)
            # No synthetic encoder labels. Mask these rows in the auxiliary
            # wheel loss. A prediction never becomes a measured observation.
            part = (
                x.features,
                x.baseline,
                x.wheel,
                x.gate,
                x.scales,
                prediction.path,
                np.zeros_like(x.wheel),
                weight,
                np.zeros_like(weight),
            )
            auxiliary.append(
                Batch(
                    *(
                        torch.as_tensor(v, dtype=torch.float32, device=device)
                        for v in part
                    )
                )
            )
    real = examples(context, blended, mirror=recipe.mirror, device=device)
    if not auxiliary:
        return real
    return Batch(*(torch.cat(group, 0) for group in zip(real, *auxiliary, strict=True)))
