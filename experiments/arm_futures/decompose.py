"""Separate a lift's common release error from changes between its actions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import decide, learn, models as M, trial

METRICS = ("total", "shared", "action", "change")


def decompose(predicted, actual, ok):
    """Each row is one lift. Each column is a verified release option."""
    if (
        predicted.shape != (*ok.shape, 2)
        or actual.shape != predicted.shape
        or ok.ndim != 2
        or ok.dtype != np.bool_
        or not np.isfinite(predicted[ok]).all()
        or not np.isfinite(actual[ok]).all()
    ):
        raise ValueError("invalid release positions")
    include = ok.sum(1) >= 2
    if not include.any():
        raise ValueError("need at least two verified commands at one start")
    mask = ok[include]
    n = mask.sum(1)
    delta = predicted[include].astype(float) - actual[include].astype(float)
    delta[~mask] = 0
    b = delta.sum(1) / n[:, None]
    total = np.square(delta).sum((1, 2)) / n
    shared = np.square(b).sum(1)
    action = (np.square(delta - b[:, None, :]).sum(2) * mask).sum(1) / n
    change = action * (2 * n / (n - 1))
    if not np.allclose(shared + action, total, rtol=1e-10, atol=1e-9):
        raise ValueError("release decomposition mismatch")
    return dict(total=total, shared=shared, action=action, change=change)


@torch.inference_mode()
def evaluate(dataset, policies):
    obs = dataset.observations
    goal = M.requested(obs.state)[:, :1]
    # Coordinate predictions depend on the candidate, not the requested marker.
    points = {}
    for method in decide.METHODS:
        y = decide.predict(policies, method, obs, goal).terminal
        if y is not None:
            points[method] = y.numpy()
    labels = dataset.outcomes.numpy()
    ok = (labels[..., 2] > 0.5) & obs.mask.numpy()
    n = ok.sum(1)
    values = {k: decompose(p, labels[..., :2] * M.UNIT, ok) for k, p in points.items()}
    return dict(
        starts=len(n),
        multiple_verified=int((n >= 2).sum()),
        verified_options=int(n[n >= 2].sum()),
        pairs=int(np.sum(n * (n - 1) // 2)),
        methods={
            k: dict(
                mean_mm2={m: float(x[m].mean()) for m in METRICS},
                paired_mm2={
                    base: {
                        m: summary.estimate(x[m] - values[base][m], percent=False)
                        for m in METRICS
                    }
                    for base in ("geometry", "ridge")
                    if base != k
                },
            )
            for k, x in values.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    archives, groups = {}, {}
    for part in ("matched", "appearance"):
        data = learn.Dataset.read(a.root, part, b, a.pilot)
        if data.key in (policies.meta["training"], policies.meta["development"]):
            raise ValueError("held-out identity")
        archives[part] = data.key
        groups[part] = evaluate(data, policies)
        print(part, groups[part]["multiple_verified"], flush=True)
    report = dict(
        format="action-error-by-start-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        policies=policies.key,
        archives=archives,
        source=digest(Path(__file__).read_bytes()),
        predictor=digest(Path(decide.__file__).read_bytes()),
        groups=groups,
    )
    print(R.save(a.output, canonical(report) + b"\n", a.verify))


if __name__ == "__main__":
    main()
