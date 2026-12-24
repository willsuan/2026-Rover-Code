"""Choose a plan from predictions alone. Measure it against matched outcomes."""

from __future__ import annotations

import numpy as np

from rover_dynamics.scores import errors, describe, wrapped, distribution
from .fork import STEERING

# The first target is primary. Other goals are symmetric secondary checks.
GOALS = np.array([[1.2, y, 0.0] for y in (0, -0.30, -0.15, 0.15, 0.30)])
GOALS.flags.writeable = False
CENTER = len(STEERING) // 2
PREFERENCE = tuple(sorted(range(len(STEERING)), key=lambda i: (abs(i - CENTER), i)))
METRICS = ("position_m", "yaw_rad", "average_m")


def cost(endpoint, goals=GOALS):
    """The last two output axes enumerate goals and alternative controls."""
    if (
        endpoint.ndim < 2
        or endpoint.shape[-2:] != (len(STEERING), 3)
        or goals.ndim != 2
        or goals.shape[1] != 3
        or not len(goals)
        or not np.isfinite(endpoint).all()
        or not np.isfinite(goals).all()
    ):
        raise ValueError("invalid endpoint set or goals")
    delta = endpoint.astype(float)[..., None, :, :] - goals[:, None, :]
    return np.linalg.norm(delta[..., :2], axis=-1) + 0.4 * abs(wrapped(delta[..., 2]))


def choose(costs):
    """Break exact ties independently of the ordering of candidate scores."""
    if (
        costs.ndim < 1
        or costs.shape[-1] != len(STEERING)
        or not np.isfinite(costs).all()
    ):
        raise ValueError("candidate costs")
    order = np.array(PREFERENCE)
    return order[costs[..., order].argmin(axis=-1)]


def realized(choice, reference, collision):
    """Return one observation per drive, branch and goal, with no filtering."""
    if (
        reference.ndim != 4
        or reference.shape[1] != 3
        or reference.shape[-1] != len(STEERING)
        or reference.shape[:-1] != choice.shape
        or collision.shape != (*choice.shape[:2], len(STEERING))
        or collision.dtype != np.bool_
        or not np.isfinite(reference).all()
        or choice.dtype.kind not in "iu"
        or np.any((choice < 0) | (choice >= len(STEERING)))
    ):
        raise ValueError("invalid plan selection or truth")

    def selected(a):
        return np.take_along_axis(a, choice[..., None], -1)[..., 0]

    actual = selected(reference)
    regret = actual - reference.min(axis=-1)
    return dict(
        cost_m=actual,
        regret_m=regret,
        optimal=regret == 0.0,
        within_2cm=regret <= 0.02,
        contact=selected(collision[:, :, None, :]),
        center=choice == CENTER,
    )


def decisions(values):
    def block(s):
        stats = {
            k: distribution(a[:, :, s].reshape(-1))
            for k, a in values.items()
            if a.dtype != np.bool_
        }
        count = {
            k: int(a[:, :, s].sum()) for k, a in values.items() if a.dtype == np.bool_
        }
        n = values["regret_m"][:, :, s].size
        return dict(
            n=n, counts=count, rates={k: v / n for k, v in count.items()}, **stats
        )

    return dict(straight=block(slice(0, 1)), offset=block(slice(1, None)))


def reduction(x):
    """Arithmetic mean over all axes except independent drives."""
    return x.reshape(len(x), -1).mean(axis=1)


def forecast(path, data):
    observations = errors(path, data.path)
    grouped = {k: data.grouped(a) for k, a in observations.items()}
    independent = {k: reduction(grouped[k]) for k in METRICS}
    summary = {"all": describe(observations)}
    for part, subset in (("level", slice(0, 1)), ("raised", slice(1, 3))):
        summary[part] = describe(
            {k: a[:, subset].reshape(-1) for k, a in grouped.items()}
        )
    # Difference of endpoint errors = error in the estimated intervention.
    # Subtract yaw angles before wrapping to preserve the branch difference.
    delta = data.grouped(path[:, -1].astype(float) - data.path[:, -1])
    change = delta[:, 1:] - delta[:, :1]
    effect = dict(
        effect_m=np.linalg.norm(change[..., :2], axis=-1),
        effect_rad=abs(wrapped(change[..., 2])),
    )
    summary["change"] = describe({k: a.reshape(-1) for k, a in effect.items()})
    independent.update({k: reduction(a) for k, a in effect.items()})
    return summary, independent


def compare(values):
    """Paired comparisons use the same 4,000 resamples of independent groups."""
    from rover_dynamics.scores import paired

    pairs = [
        ("height", "ridge"),
        ("height", "motion"),
        ("ordinary", "blind"),
        ("paired", "blind"),
        ("paired", "ordinary"),
        ("paired", "height"),
        ("ordinary", "height"),
        ("paired", "motion"),
    ]
    if "center" in values:
        pairs.extend((k, "center") for k in ("motion", "height", "ordinary", "paired"))
    a = {}
    b = {}
    columns = {}
    for k, ref in pairs:
        pair = k + "_vs_" + ref
        fields = sorted(values[k].keys() & values[ref].keys())
        if not fields:
            raise ValueError("empty paired comparison")
        columns[pair] = fields
        for f in fields:
            name = (pair, f)
            a[name] = values[k][f]
            b[name] = values[ref][f]
    raw = paired(a, b)
    stats = raw.pop("candidate_minus_reference")
    raw["candidate_minus_reference"] = {
        p: {f: stats[p, f] for f in fields} for p, fields in columns.items()
    }
    return raw


def ranking(data, forecasts):
    if data.plans != len(STEERING):
        raise ValueError("need seven plans per branch")
    truth = cost(data.grouped(data.path[:, -1]))
    contact = data.grouped(data.contact.any(axis=1))
    indices = {"center": np.full(truth.shape[:-1], CENTER, dtype=np.int64)}
    for k, path in forecasts.items():
        if path.shape != data.path.shape:
            raise ValueError("ranking path shape")
        indices[k] = choose(cost(data.grouped(path[:, -1])))
    stats = {}
    independent = {}
    for name, index in indices.items():
        outcomes = realized(index, truth, contact)
        stats[name] = decisions(outcomes)
        scores = {}
        for which, s in (("straight", slice(0, 1)), ("offset", slice(1, None))):
            for key in ("regret_m", "optimal", "within_2cm", "contact"):
                scores[which + "_" + key] = reduction(outcomes[key][:, :, s])
        independent[name] = scores
    return stats, independent, indices
