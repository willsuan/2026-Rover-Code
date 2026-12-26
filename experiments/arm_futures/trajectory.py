"""Optional three-dimensional forecasts on the known controller phases.

This diagnostic reads frozen predictors. No path observation, fitted
readout or measured timestamp has a route back into policy selection.
"""

from __future__ import annotations

import numpy as np
from grip_depth.contact import DESTINATION


TRAVEL = np.arange(11) / 10.0
LOWER = np.arange(1, 5) / 4.0
STEPS = (
    "depart",
    *(f"travel_{10 * i}" for i in range(1, 11)),
    "arrive",
    *(f"lowering_{25 * i}" for i in range(1, 5)),
    "lower",
    "release",
    "verified",
)
N = len(STEPS)


def measurement(trace):
    """Linearly interpolate actual load centers only for verified transfers."""
    samples = np.array([r[0] for r in trace], float)
    points = np.array([r[5:8] for r in trace])
    depart, arrive, lower, release = (
        next(r[0] for r in trace if r[1] == phase)
        for phase in ("depart", "arrive", "lower", "release")
    )
    # The controller dwells at its travel and lowering endpoints for
    # 180 and 220 ms respectively. Exclude these dwells from the clocks.
    clock = np.r_[
        depart + TRAVEL * (arrive - depart - 180),
        arrive,
        arrive + LOWER * (lower - arrive - 220),
        lower,
        release,
        samples[-1],
    ]
    if (
        trace[-1][1] != "verify"
        or (np.diff(samples) <= 0).any()
        or (np.diff(clock) <= 0).any()
        or len(clock) != N
    ):
        raise ValueError("invalid trajectory phases")
    path = np.column_stack([np.interp(clock, samples, p) for p in points.T])
    return dict(ms=clock.tolist(), path_m=path.tolist())


def progress(t):
    """Fifth-order rest-to-rest interpolation."""
    return t**3 * (10 - 15 * t + 6 * t**2)


def geometry(obs):
    """Cartesian translation and nominal height, in metres in the bench frame."""
    from . import models as M

    state = obs.state.double().numpy()
    axis = state[:, 2:4]
    normal = np.column_stack([-axis[:, 1], axis[:, 0]])
    chosen = state[:, :2] * 0.1 + [0.50, 0.083]
    source = chosen - state[:, 7:8] * 0.030 * axis - state[:, 6:7] * 0.004 * normal
    turn = np.arctan2(axis[:, 1], axis[:, 0]) + state[:, 4]
    c, s = np.cos(turn), np.sin(turn)
    basis = np.stack((c, s, -s, c), -1).reshape(-1, 2, 2)
    local = obs.actions.double().numpy()[..., 2:] * (M.UNIT / 1000.0)
    target = np.array(DESTINATION[:2]) + local @ basis
    alpha = np.r_[progress(TRAVEL), np.ones(N - len(TRAVEL))]
    z = np.r_[np.ones(len(TRAVEL) + 1), 1.0 - progress(LOWER), np.zeros(3)]
    xyz = np.empty((*target.shape[:2], N, 3))
    xyz[..., :2] = source[:, None, None, :] + alpha[None, None, :, None] * (
        target[:, :, None, :] - source[:, None, None, :]
    )
    xyz[..., 2] = DESTINATION[2] + 0.108 * z
    return xyz


def design(obs, frozen):
    """Compare a linear feature readout to one enriched by the latent ensemble."""
    import torch
    from . import models as M

    with torch.inference_mode():
        plain = M.lean(obs)
        features = [plain]
        for model in frozen:
            state = model.context(obs)
            prediction = model.target(obs.actions[..., 2:]) + model.future(state)
            features.extend((state, prediction))
        return dict(
            ridge=plain.double().numpy(),
            latent=torch.cat(features, -1).double().numpy(),
        )


def aligned(rows, mask):
    labels = np.zeros((*mask.shape, N, 3))
    for i, j in zip(*np.nonzero(mask), strict=True):
        labels[i, j] = rows[i]["rollouts"][j]["trajectory"]["path_m"]
    return labels


def fit(dataset, frozen):
    """Train fixed regularized diagnostics, after the policies are frozen."""
    obs = dataset.observations
    ok = dataset.outcomes.numpy()[..., 2] > 0.5
    difference = aligned(dataset.rows, ok)[ok] - geometry(obs)[ok]
    y = difference.reshape(len(difference), N * 3)
    weights = {}
    for key, x in design(obs, frozen).items():
        x = x[ok]
        matrix = x.T @ x + 10.0 * np.eye(x.shape[1])
        weights[key] = np.linalg.solve(matrix, x.T @ y).astype(np.float32)
    return weights


def predict(obs, policies):
    original = geometry(obs)
    out = dict(geometry=original)
    for key, x in design(obs, policies.models["latent"]).items():
        delta = x @ policies.paths[key]
        out[key] = original + delta.reshape(original.shape)
    return out


def evaluate(dataset, policies):
    from active_grasp import summary

    ok = dataset.outcomes.numpy()[..., 2] > 0.5
    if not ok.any():
        return None
    truth = aligned(dataset.rows, ok)
    reports = {}
    error = {}
    for k, v in predict(dataset.observations, policies).items():
        distances = np.linalg.norm(truth[ok] - v[ok], axis=-1) * 1000.0
        mean = distances.mean(-1)
        reports[k] = dict(
            actions=len(mean),
            avg_mm=float(mean.mean()),
            worst_p95_mm=float(np.quantile(distances.max(-1), 0.95)),
            mean_step_mm=distances.mean(0).tolist(),
        )
        e = np.zeros_like(ok, dtype=float)
        e[ok] = mean
        error[k] = e.sum(1)[ok.any(1)] / ok.sum(1)[ok.any(1)]
    return dict(
        starts=int(ok.any(1).sum()),
        steps=list(STEPS),
        methods=reports,
        contrasts_mm={
            left + "_minus_" + right: summary.estimate(
                error[left] - error[right], percent=False
            )
            for left, right in (
                ("latent", "geometry"),
                ("latent", "ridge"),
                ("ridge", "geometry"),
            )
        },
    )
