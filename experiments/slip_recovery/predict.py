"""Measure portable observers on fixed recordings, with drive-level outputs."""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from ground_motion import profile as earlier
from rover_replay.records import canonical, digest
from wheel_localization.signals import integrate, DT
from . import dataset as D, protocol as P

END, PATH, SCALE, MISSING = range(4)


def source():
    return {
        **P.identity(),
        "predict": digest(Path(__file__).read_bytes()),
        "previous": earlier.PROFILE,
        "profile": digest(Path(earlier.__file__).read_bytes()),
    }


def results(truth, omega, velocity, *, scale=None, missing=None):
    pose = integrate(velocity, omega)
    e = np.linalg.norm(pose[..., :2] - truth[..., :2], axis=-1)
    total = np.zeros(len(e))
    if scale is not None:
        if (
            scale.shape != e.shape
            or not np.isfinite(scale).all()
            or (scale <= 0.0).any()
        ):
            raise ValueError("invalid predictive scale")
        total = DT * scale.astype(float).sum(1)
    absent = np.zeros(len(e)) if missing is None else missing.sum(-1)
    return np.stack([e[:, -1], e.mean(1), total, absent], axis=-1)


def measure(data, nets):
    output = {}
    for mode in P.I.MODES:
        b = data.view(mode)
        base = b.choices[..., 0, :]
        vs = b.mask[..., 1:]
        missing = ~vs.any(axis=-1)
        if mode == "dual":
            output["local"] = results(data.truth, b.omega, base)
            for i, k in enumerate(("ground", "stereo"), 1):
                speed = np.where(b.mask[..., i, None], b.choices[..., i, :], base)
                output[k] = results(data.truth, b.omega, speed, missing=~b.mask[..., i])
        for name, net in nets.items():
            if net.mode != mode:
                continue
            p = net(b)
            if (
                not np.array_equal(p.velocity[missing], base[missing])
                or not np.array_equal(p.scale[missing], b.scale[missing])
                or p.weights[~b.mask].any()
                or (p.weights < 0).any()
                or not np.allclose(p.weights.sum(-2), 1.0, rtol=0.0, atol=1.0e-6)
            ):
                raise ValueError("invalid masked observer")
            output[name] = results(
                data.truth, b.omega, p.velocity, scale=p.scale, missing=missing
            )
    if len(output) != len(nets) + 3:
        raise ValueError("unrecognized model")
    return output


def seed_name(name, seed):
    return f"{name}-{seed}"


def seed_means(a):
    """Average prediction errors across seeds. No combined model is deployed."""
    for recipe in P.NAMES:
        a[recipe] = np.mean([a[seed_name(recipe, k)] for k in P.SEEDS], axis=0)
    return a


@dataclass(frozen=True)
class Choice:
    training: tuple
    nets: dict
    winner: str
    raw: bytes


def select(inputs, root):
    base, dev, add, views = inputs.training()
    val = D.join([dev, *views])
    old = earlier.load()
    models = {f"original-{k}": v for k, v in old.models.items()}
    picked = {}
    for recipe in P.NAMES:
        mode, arm = recipe.split("-")
        keys = {**base.keys, **add[P.source(arm)].keys, **val.keys}
        for seed in P.SEEDS:
            tag = seed_name(recipe, seed)
            models[tag], picked[tag] = P.load(
                root, mode, arm, seed, pilot=inputs.pilot, keys=keys
            )
    scores = seed_means(measure(val, models))

    def point(v):
        return P.score(
            np.sqrt(v[:, END] ** 2 + 1e-9), len(dev.truth), len(views[0].truth)
        )

    overview = {k: point(v) for k, v in scores.items()}
    for tag, record in picked.items():
        if abs(overview[tag]["objective"] - record["objective"]) > 4e-6:
            raise ValueError("could not reproduce development error")
    winner = min(picked, key=lambda key: overview[key]["objective"])
    raw = (
        canonical(
            dict(
                format="slip-choice-1",
                scope="synthetic",
                pilot=inputs.pilot,
                inputs={
                    **base.keys,
                    **val.keys,
                    **{k: v for a in add.values() for k, v in a.keys.items()},
                },
                code=source(),
                models={k: v.key for k, v in models.items()},
                chosen=winner,
                scores=overview,
                best_overall=min(overview, key=lambda key: overview[key]["objective"]),
            )
        )
        + b"\n"
    )
    return Choice((base, dev, *add.values(), views[0]), models, winner, raw)
