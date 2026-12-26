"""Compare selectors on the same seven motions. This module has no actuators.

The reference strip score uses the same stereo exposure as the learned model.
A second vote on bad input cannot detect every sensor association error.
"""

from __future__ import annotations

import numpy as np

from contact_study import screen, metrics
from . import assessment as a


def calibrate(models, geometry, support, actual, strike):
    """The strip threshold and prediction thresholds are fitted separately."""
    return dict(
        geometry={
            str(level): vars(screen.calibrate(geometry, support, strike, level))
            for level in screen.LEVELS
        },
        models={
            name: a.calibrate(pred, support, actual, strike)
            for name, pred in models.items()
        },
    )


def masks(prediction, geometry, support, calibration, name, level):
    """Vetoes compose by intersection. A rejected score or empty view stays rejected."""
    strip = calibration["geometry"][str(level)]
    risk = calibration["models"][name]["levels"][str(level)]
    if any(c["percent"] != level for c in (strip, risk)):
        raise ValueError("wrong scene level")
    height = a.admit(geometry, support, strip)
    screen_only = a.admit(prediction.probability, support, risk)
    return dict(height=height, screen=screen_only, guarded=height & screen_only)


def evaluate(models, geometry, support, actual, strike, calibration):
    """Return all decisions before outcome comparisons, with −1 for no choice."""
    if not models or not set(models) <= set(calibration["models"]):
        raise ValueError("unregistered forecasts")
    traces = {}
    report = {}
    events = {}
    for name, pred in models.items():
        pred.check(len(strike))
        methods = pred.ranks()
        accuracy = a.accuracy(pred, actual, strike)
        uncertainty, _ = a.intervals(
            pred, actual, calibration["models"][name]["radius"]
        )
        scores = {}
        for threshold in screen.LEVELS:
            gates = masks(pred, geometry, support, calibration, name, threshold)
            if threshold == 1:
                gates["support"] = support
            for gate, allowed in gates.items():
                mode = gate if gate == "support" else f"{gate}{threshold}"
                key = f"{name}.{mode}"
                scores[mode] = {}
                traces[key + ".admitted"] = allowed
                for method, rank in methods.items():
                    values, summary = a.choices(rank, allowed, actual, strike)
                    traces[key + "." + method] = summary["selected"].astype("i1")
                    scores[mode][method] = values
                    events[(name, mode, method)] = summary
        report[name] = dict(accuracy=accuracy, uncertainty=uncertainty, choices=scores)
    common = dict(
        groups=len(strike),
        positive=int(strike.any(axis=1).sum()),
        support=int(support.sum()),
        unsupported=int((~support.any(axis=1)).sum()),
        geometry=metrics.discrimination(geometry, strike),
        models=report,
    )
    return common, traces, events


def comparisons(events):
    """Pre-specified primary endpoint comparison and dependent exploratory views."""
    anchor = ("paired", "guarded1", "endpoint")
    focus = ("sadl", "guarded1", "endpoint")
    if anchor not in events or focus not in events:
        raise ValueError("missing primary or reference")
    for name, gate, method in sorted(events):
        key = name, gate, method
        if gate not in ("screen1", "guarded1", "guarded5"):
            continue
        if method == "endpoint" and name != "paired":
            if gate == "guarded1" or name in (
                "sadl",
                "ensemble",
                "student",
                "hybrid",
                "frozen",
            ):
                yield key, ("paired", gate, "endpoint")
        if (
            gate == "guarded1"
            and method != "endpoint"
            and name
            in ("sadl", "ensemble", "hybrid", "frozen", "student", "supervised")
        ):
            yield key, (name, gate, "endpoint")
            if method == "direct":
                yield key, (name, gate, "latent")
    for name, reference in (
        ("sadl", "plain"),
        ("sadl", "supervised"),
        ("sadl", "sig"),
        ("sadl", "variance"),
        ("student", "small"),
        ("student", "ensemble"),
        ("ensemble", "sadl"),
        ("sadl", "pooled"),
        ("hybrid", "sadl"),
        ("frozen", "sadl"),
        ("hybrid", "frozen"),
    ):
        key, base = (name, *anchor[1:]), (reference, *anchor[1:])
        if key in events and base in events:
            yield key, base


def bootstrap(events, draws=4000, seed=4499):
    """Resample starts once for all contrasts. Never treat goals or plans as IID."""
    if type(draws) is not int or draws < 1:
        raise ValueError("replicates")
    pairs = list(comparisons(events))
    steps = []
    for candidate, baseline in pairs:
        for stat in ("useful", "strike", "terminal", "held"):
            x, y = events[candidate][stat], events[baseline][stat]
            if (
                x.shape != y.shape
                or x.ndim != 2
                or x.shape[1] != 5
                or x.dtype != bool
                or y.dtype != bool
            ):
                raise ValueError("incompatible choices")
            delta = x.astype(float) - y
            for suffix, change in (
                ("", delta[:, 0]),
                ("_offset", delta[:, 1:].mean(1)),
            ):
                steps.append(
                    (
                        ".".join(candidate) + " vs " + ".".join(baseline),
                        stat + suffix,
                        change,
                    )
                )
    rows = np.column_stack([change for _, _, change in steps])
    n, dim = rows.shape
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, dim))
    # Multinomial counts preserve the exact draw order of assessment.paired.
    # Differences are multiples of 1/4, accumulated exactly in binary64.
    for first in range(0, draws, 64):
        count = min(64, draws - first)
        picks = rng.integers(0, n, size=(count, n))
        weights = np.bincount(
            (picks + n * np.arange(count)[:, None]).ravel(), minlength=count * n
        ).reshape(count, n)
        samples[first : first + count] = weights @ rows / n
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    result = {}
    for i, (key, stat, change) in enumerate(steps):
        result.setdefault(key, {})[stat] = dict(
            delta=float(change.mean()),
            lo=float(bounds[0, i]),
            hi=float(bounds[1, i]),
            gain=int((change > 0).sum()),
            loss=int((change < 0).sum()),
        )
    return result


def primary(comparisons):
    key = "sadl.guarded1.endpoint vs paired.guarded1.endpoint"
    changes = comparisons[key]
    required = dict(
        useful_interval_positive=changes["useful"]["lo"] > 0,
        no_more_strikes=changes["strike"]["delta"] <= 0,
        no_more_holds=changes["held"]["delta"] <= 0,
    )
    return dict(key=key, criteria=required, passes=all(required.values()))
