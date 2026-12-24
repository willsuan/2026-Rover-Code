"""Inference on measured channels only. No physics, fitting or device calls."""

from __future__ import annotations

import numpy as np

from ground_motion import inputs, profile as original
from visual_response import profile as prior, window
from wheel_localization import signals
from . import features as F

FORECASTS = ("identified", "recurrent", "decay", *F.TYPES)


def proposals(readers, history, features, plan):
    """One explicit information boundary for all six forecasts."""
    if len(history.actions) != len(features):
        raise ValueError("unmatched history")
    state = prior.load().condition(history)
    base = state.predict(plan).twist.astype("f4")
    fitted = state.conditions.state.predict(plan).twist.astype("f4")
    temporary = F.correct(
        base, np.broadcast_to(F.decay(features, plan.shape[1]), base.shape[:2])
    )
    paths = {
        k: F.integrate(x)
        for k, x in zip(FORECASTS[:3], (fitted, base, temporary), strict=True)
    }
    aux = {}
    for kind in F.TYPES:
        y = readers.models[kind].condition(features).apply(plan, base)
        paths[kind] = y.path
        aux[kind] = y
    return paths, aux


def predict(readers, q, u, ground):
    """All complete two-second queries. No future image enters the predictor."""
    n = u.shape[1]
    if len(u) != 1 or n < F.PAST + F.FUTURE:
        raise ValueError("need at least four seconds")
    velocity = np.concatenate(
        [q.choices[..., 2, :], q.omega[..., None]], axis=-1
    ).astype("f4")
    features = F.channels(u, velocity, q.choices[..., 0, :], q.mask[..., 2], ground)
    ends = range(F.PAST, n - F.FUTURE + 1)

    def past(a):
        return np.stack([a[0, i - F.PAST : i] for i in ends])

    history = window.History(past(u), past(velocity))
    plan = np.stack([u[0, i : i + F.FUTURE] for i in ends])
    paths, aux = proposals(readers, history, past(features), plan)
    rows = []
    for j, i in enumerate(ends):
        available = q.mask[0, i - F.PAST : i, 1:]
        rows.append(
            dict(
                completed=i,
                horizon=F.FUTURE,
                no_ground=int((~available[:, 0]).sum()),
                no_stereo=int((~available[:, 1]).sum()),
                neither=int((~available.any(1)).sum()),
                as_issued={k: path[j].tolist() for k, path in paths.items()},
                predicted_fraction={
                    k: x.attenuation[j].tolist() for k, x in aux.items()
                },
                scale_m={k: x.scale[j].tolist() for k, x in aux.items()},
            )
        )
    return rows


def evaluate(raw, readers):
    """Compute both tracking and prediction without feeding a new gate into an old model."""
    if set(raw) != {"raw", "ground", "images", "quality"}:
        raise ValueError("unexpected sensor fields")
    q = inputs.prepare(raw, "dual")
    observations = readers.observer(q)
    previous = original.load().models["dual"](q)
    available = q.mask[0, :, 1:]
    neither = ~available.any(1)
    local = q.choices[0, :, 0]
    if (
        not np.array_equal(observations.velocity[0, neither], local[neither])
        or not np.array_equal(observations.scale[0, neither], q.scale[0, neither])
        or observations.weights[~q.mask].any()
    ):
        raise ValueError("masked motion changed")
    velocities = dict(
        local=local,
        stereo=q.choices[0, :, 2],
        floor=np.where(available[:, 0, None], q.choices[0, :, 1], local),
        previous=previous.velocity[0],
        targeted=observations.velocity[0],
    )
    poses = {k: signals.integrate(v[None], q.omega)[0] for k, v in velocities.items()}
    rows = []
    for j, ok in enumerate(available):
        methods = {
            k: dict(
                velocity=v[j].tolist(),
                pose=dict(zip(("x", "y", "yaw"), poses[k][j].tolist(), strict=True)),
            )
            for k, v in velocities.items()
        }
        rows.append(
            dict(
                index=j + 1,
                observer=methods,
                ground=bool(ok[0]),
                stereo=bool(ok[1]),
                fallback=bool(neither[j]),
                heading_radps=float(q.omega[0, j]),
                weights=observations.weights[0, j].tolist(),
                scale_mps=float(observations.scale[0, j]),
            )
        )
    return rows, predict(readers, q, raw["raw"][..., :2], raw["ground"])
