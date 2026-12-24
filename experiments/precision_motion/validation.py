"""One development score per candidate, averaged over physical motions."""

import numpy as np

WEIGHTS = {
    "hard": 0.28,
    "ordinary": 0.25,
    "random": 0.15,
    "outage": 0.15,
    "offset": 0.12,
    "mixed": 0.05,
}


def score(dev, positions):
    truth = dev.truth
    if positions.shape != truth.shape or not np.isfinite(positions).all():
        raise ValueError("invalid validation positions")
    distance = np.linalg.norm(positions[..., :2] - truth[..., :2], axis=-1)
    summaries = {}
    cost = 0.0
    for name, weight in WEIGHTS.items():
        errors = distance[dev.groups[name]].mean(axis=1)
        end = errors[:, -1]
        summary = dict(
            n=len(errors),
            mean_m=float(end.mean()),
            path_m=float(errors.mean()),
            p95_m=float(np.quantile(end, 0.95)),
        )
        summaries[name] = summary
        cost += weight * (
            summary["mean_m"] + 0.50 * summary["path_m"] + 0.20 * summary["p95_m"]
        )
    excess = max(0.0, summaries["ordinary"]["mean_m"] - 0.0095)
    return dict(cost_m=cost + 1.5 * excess, excess_m=excess, groups=summaries)
