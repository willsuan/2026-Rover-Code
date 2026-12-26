"""Evaluate a frozen roster using only ten previous intervals and proposed commands."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from action_latents import capacity
from rover_replay.records import digest, canonical, parse
from . import network as nn, mechanics, train

LEARNED = tuple(nn.DESIGNS)
CONTROLS = (
    "immediate",
    "hold",
    "lag",
    "saturated",
    "partial",
    "retain",
    "command",
    "blend",
)


def velocity(three):
    array = np.stack(three)
    if len(three) != len(train.SEEDS) or not np.isfinite(array).all():
        raise ValueError("incomplete ensemble")
    return np.mean(array, axis=0, dtype=float)


def separate(three, poses):
    members = np.stack([mechanics.integrate(rates.astype(float)) for rates in three])
    return np.sqrt(
        np.mean(
            np.sum((members[:, :, -1, :2] - poses[None, :, -1, :2]) ** 2, axis=-1),
            axis=0,
        )
    )


@dataclass(frozen=True)
class Roster:
    linear: mechanics.Response
    saturated: mechanics.Response
    commands: object
    models: dict
    identity: dict

    @classmethod
    def load(cls, root):
        raw = (root / "identified.json").read_bytes()
        priors = parse(raw)
        if canonical(priors) != raw:
            raise ValueError("unrecognized plant")
        fits = train.readers(priors)
        identity = {"physics": digest(raw)}
        models = {}
        for k in LEARNED:
            models[k] = []
            for seed in train.SEEDS:
                model, key = train.read(root, k, seed, identity["physics"])
                identity[f"{k}-{seed}"] = key
                models[k].append(model)
        return cls(*fits, models, identity)

    def physical(self, q):
        a = mechanics.benchmarks(q, self.linear, self.saturated)
        a["command"] = self.commands.rates(q)
        a["blend"] = 0.5 * (a["command"] + a["saturated"])
        if set(a) != set(CONTROLS):
            raise ValueError("incomplete controls")
        return {k: mechanics.integrate(x) for k, x in a.items()}

    @torch.no_grad()
    def learned(self, q, kind, diagnose):
        packet = nn.encode(q, self.saturated, self.commands, nn.DESIGNS[kind])
        rates = []
        diagnostic = []
        for model in self.models[kind]:
            result = model(**packet)
            rates.append(result["rates"].numpy())
            if diagnose:
                diagnostic.append(
                    {
                        key: capacity.description(result[key][:, -1])
                        for key in ("observed", "projected", "latent")
                    }
                )
        poses = mechanics.integrate(velocity(rates))
        return poses, separate(rates, poses), diagnostic

    def run(self, q, *, diagnose=False):
        poses = self.physical(q)
        spread = {}
        diagnostics = {}
        for k in LEARNED:
            poses[k], spread[k], diagnostics[k] = self.learned(q, k, diagnose)
        return poses, spread, diagnostics
