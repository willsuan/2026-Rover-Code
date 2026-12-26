"""Forecast from causal fields. Noise is drawn once per start and sample."""

from __future__ import annotations

import torch
from . import field, views
from .distances import DRAWS

SIMPLE = (*views.METHODS, "raw_gaussian", "mean", "gaussian")
STEPS = (2, 4, 8)
ACTION = ("warp", "rigid", "seen", "actions")


def shared(start, n):
    if (
        type(start) is not int
        or type(n) is not int
        or not (0 <= start < 100000)
        or not (1 <= n <= 128)
    ):
        raise ValueError("invalid sample stream")
    parts = []
    for i in range(start, start + n):
        stream = torch.Generator().manual_seed(109709 + i)
        parts.append(torch.randn((DRAWS, 1, 40, 108), generator=stream))
    return torch.stack(parts, 1)


def pooled(d):
    return {
        k: v.mean(1, keepdim=True).expand_as(v) if k in ACTION else v
        for k, v in d.items()
    }


@torch.no_grad()
def generator(model, d, noise, count):
    mu = model.mean(d)
    return field.add(
        d, mu + model.after.unpack(model.flow.draw(model.flow.context(d), noise, count))
    )


@torch.no_grad()
def predict(model, d, noise, *, steps=STEPS, controls=True):
    if (
        not steps
        or len(set(steps)) != len(steps)
        or any(k not in STEPS for k in steps)
        or noise.shape != (DRAWS, len(d["camera"]), 1, 40, 108)
    ):
        raise ValueError("incomplete forecast request")
    results = {}
    for name in views.METHODS:
        results[name] = views.baseline(d, name)[None]
    mu = model.mean(d)
    results["mean"] = field.add(d, mu)[None]
    results["raw_gaussian"] = field.add(d, model.raw.unpack(noise))
    results["gaussian"] = field.add(d, mu + model.after.unpack(noise))
    context = model.flow.context(d)
    if controls:
        flat = pooled(d)
        results["flat_mean"] = field.add(flat, model.mean(flat))[None]
    for k in steps:
        latent = model.flow.draw(context, noise, k)
        results["flow_" + str(k)] = field.add(d, mu + model.after.unpack(latent))
        if controls:
            results["flat_" + str(k)] = generator(model, flat, noise, k)
    return results


@torch.no_grad()
def symmetry(model, d, noise, count):
    order = [5, 4, 3, 6, 0, 2, 1]
    other = {k: v[:, order] if k in ACTION else v for k, v in d.items()}
    a = predict(model, d, noise, steps=(count,), controls=False)
    b = predict(model, other, noise, steps=(count,), controls=False)
    errors = {k: float((v[:, :, order] - b[k]).abs().max()) for k, v in a.items()}
    if max(errors.values()) > 0.002:
        raise ValueError("candidate order changed predictions")
    return errors
