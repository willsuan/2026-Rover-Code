"""Bounded release queries from measured images and departure telemetry."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import torch

from active_grasp import precise as P
from grip_depth import clearance
from rover_replay.records import canonical, digest
from . import bias, candidates as C, decide, inverse, learn, models as M

FIXED = ("first", "bank", "bank_latent", "bank_fused")
SEARCH = ("direct", "residual", "latent")
FLEXIBLE = ("analytic", "fused", "inverse", *SEARCH)
METHODS = (*FIXED, *FLEXIBLE)
RADIUS_MM = 19.999
STEPS = (1.0, 0.75, 0.50, 0.25)


@dataclass(frozen=True)
class Models:
    policies: learn.Policies
    fused: bias.Corrector
    inverse: tuple
    key: str

    @classmethod
    def read(cls, path, b, pilot):
        policies = learn.Policies.read(path, b.key, pilot)
        common, metadata, shared_key = bias.load(path, b.key, pilot)
        direct, info, inverse_key = inverse.load(path, b.key, pilot)
        for key in ("training", "development"):
            if metadata[key] != policies.meta[key] or info[key] != policies.meta[key]:
                raise ValueError("inconsistent learning archives")
        recipe = dict(
            policies=policies.key,
            shared=shared_key,
            inverse=inverse_key,
            selector=digest(Path(decide.__file__).read_bytes()),
        )
        return cls(policies, common["fused"], direct, digest(canonical(recipe)))


@dataclass(frozen=True)
class Envelope:
    poses: tuple
    obstacles: np.ndarray


def envelope(plan, camera, readers):
    """Restore both measured center bounds from the original decoded record."""
    d = plan.source
    if not d.proposed or not plan.state[10]:
        return None
    pair, rgb, z = P.window(*camera, d)
    b = readers.bundle
    measurements = P.tail.observe(pair, rgb, z, d.choice.pick, b.model)
    estimate = readers.offsets["learned"].apply(measurements["learned"])
    if estimate is None or abs(estimate.center_m) > 0.040 or estimate.radius_m > 0.012:
        return None
    measured = plan.actions[0, 2:] - plan.actions[0, :2]
    if not np.allclose(measured, [estimate.center_m * 1000, 0], atol=1.0e-5, rtol=0):
        raise ValueError("inconsistent release geometry")
    extra = b.readers[2].observe(pair, rgb, z).obstacles("color")
    poses, obstacles = P.envelope(clearance.cloud(pair), extra, d, estimate)
    return Envelope(tuple(poses), obstacles)


def lift(plan, history):
    if not plan.bank:
        raise ValueError("missing grip observations")
    return M.Observations.from_arrays(
        plan.state[None],
        plan.images[None],
        history[None],
        plan.actions[None],
        np.arange(C.K)[None] < len(plan.bank),
    )


def project(mm):
    mm = np.asarray(mm, dtype=np.float64)
    if mm.ndim not in (1, 2) or mm.shape[-1] != 2 or not np.isfinite(mm).all():
        raise ValueError("invalid release request")
    return mm / np.maximum(1, np.linalg.norm(mm, axis=-1, keepdims=True) / RADIUS_MM)


def plane_grid(width, spacing):
    t = np.arange(-width, width + 1) * spacing
    return np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)


COARSE = plane_grid(6, 1.5)
FINE = plane_grid(3, 0.25)


def center(obs):
    return (obs.actions[0, 0, 2:] - obs.actions[0, 0, :2]).numpy().astype(
        float
    ) * M.UNIT


def alternative(obs, mm):
    """Batch query points in the same action representation used during fitting."""
    if len(obs.state) != 1 or not obs.mask[0, 0] or not len(mm):
        raise ValueError("missing release state")
    count = math.ceil(len(mm) / C.K)
    x = obs.select(torch.zeros(count, dtype=torch.long))
    values = np.zeros((count * C.K, 4), np.float32)
    values[: len(mm)] = np.column_stack((mm, mm + center(obs)))
    act = torch.from_numpy(values.reshape(count, C.K, 4)) / M.UNIT
    mask = torch.arange(count * C.K).reshape(count, C.K) < len(mm)
    return replace(x, actions=act, mask=mask)


def search(obs, goal, models, method, start):
    if method not in SEARCH:
        raise ValueError("unsupported search")

    def best(x):
        batch = alternative(obs, x)
        q = goal.expand(len(batch.state), -1, -1)
        forecast = decide.predict(models.policies, method, batch, q)
        scores = forecast.score[:, 0][batch.mask]
        if not torch.isfinite(scores).all() or scores.numel() != len(x):
            raise ValueError("invalid search scores")
        index = int(scores.argmax().item())
        return x[index], float(scores[index])

    coarse, first = best(project(start + COARSE))
    fine, second = best(project(coarse + FINE))
    return fine, dict(
        coarse_mm=coarse.tolist(), coarse_score=first, refined_score=second
    )


def screen(plan, evidence, base, proposal):
    """At most four new clearance tests. Use an existing checked fallback."""
    if not 0 <= base < len(plan.bank):
        raise ValueError("invalid fallback choice")
    fallback = plan.bank[base]
    if evidence is None:
        return fallback, 0.0, 0
    start = np.array(fallback.landing.offset_m)
    world = project(proposal) @ C.axes(plan.source) / 1000
    for i, t in enumerate(STEPS):
        offset = start + t * (world - start)
        if C.admissible(plan.source, offset, evidence.poses, evidence.obstacles):
            landing = replace(plan.source.landing, offset_m=tuple(map(float, offset)))
            return replace(plan.source, landing=landing), t, i + 1
    return fallback, 0.0, len(STEPS)


@dataclass(frozen=True)
class Choice:
    release: object
    info: dict


@torch.inference_mode()
def choose(method, plan, obs, marker_mm, models, evidence=None):
    """Only a permitted proposal, requested marker and pre-branch readings enter."""
    if (
        method not in METHODS
        or not plan.bank
        or np.shape(marker_mm) != (2,)
        or not np.isfinite(marker_mm).all()
        or np.linalg.norm(marker_mm) > 12.0001
        or not np.array_equal(obs.mask.numpy(), np.arange(C.K)[None] < len(plan.bank))
    ):
        raise ValueError("unsupported marker or bank")
    local = C.axes(plan.source) @ marker_mm
    goal = torch.tensor(local, dtype=torch.float32)[None, None] / M.UNIT
    if method == "first":
        return Choice(plan.source, dict(slot=0))
    if method == "bank_fused":
        selected = models.fused.predict(obs).rank(goal).choice(obs.mask)
    else:
        kind = "latent" if method == "bank_latent" else "geometry"
        selected = decide.select(models.policies, kind, obs, goal)
    slot = int(selected.item())
    if slot < 0:
        raise ValueError("no fallback despite active release")
    if method in FIXED:
        return Choice(plan.bank[slot], dict(slot=slot))
    if evidence is None:
        return Choice(
            plan.bank[slot],
            dict(fallback=slot, checked=0, fraction=0.0, request_mm=None),
        )
    analytic = local - center(obs)
    diagnostics = {}
    if method == "analytic":
        proposed = analytic
    elif method == "fused":
        forecast = models.fused.predict(obs)
        delta = forecast.offset_mm[0]
        proposed = analytic - delta
        diagnostics = dict(
            correction_mm=delta.tolist(), radius_mm=float(forecast.radius_mm[0])
        )
    elif method == "inverse":
        prediction, spread = inverse.infer(models.inverse, obs, goal[:, 0])
        proposed = prediction[0].numpy()
        diagnostics = dict(spread_mm=float(spread.item()))
    else:
        proposed, diagnostics = search(obs, goal, models, method, project(analytic))
    target = project(proposed)
    chosen, fraction, checks = screen(plan, evidence, slot, target)
    return Choice(
        chosen,
        dict(
            fallback=slot,
            request_mm=target.tolist(),
            raw_mm=proposed.tolist(),
            fraction=fraction,
            checked=checks,
            **diagnostics,
        ),
    )
