"""Time-ordered issue and reply streams. Labels never enter the issue call."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .. import assessment
from . import monitor, radius
from .tape import Tape

REPORTS = {
    "normal": (500_000_000, 1),
    "slow": (2_500_000_000, 1),
    "sparse": (500_000_000, 4),
    "sparse_slow": (2_500_000_000, 4),
    "missing": (500_000_000, 0),
}


@dataclass(frozen=True)
class Trace:
    count: np.ndarray
    predictions: dict[str, np.ndarray]


def issue(record: Tape, prior, treatment):
    radius.vector(prior, len(record.route))
    if (prior <= 0).any():
        raise ValueError("nonpositive prediction")
    delay, interval = REPORTS[treatment]
    streams = []
    for route in np.unique(record.route):
        book = monitor.Monitor(record.fixed, delay)
        indices = np.flatnonzero(record.route == route)
        next_label = 0
        for row in indices:
            now = int(record.start[row])
            # Check the delivery clock before touching earlier labels.
            while interval and next_label < len(indices):
                before = indices[next_label]
                capture = int(record.end[before])
                arrival = capture + delay
                if arrival >= now:
                    break
                book.receive(
                    arrival,
                    int(record.start[before]),
                    capture,
                    float(record.error[before]),
                    valid=True,
                )
                next_label += interval
            streams.append(
                book.issue(now, float(record.scaled[row]), float(prior[row]))
            )
    count = np.array([p.feedback for p in streams], dtype=np.int64)
    values = {k: np.array([getattr(p, k) for p in streams]) for k in monitor.METHODS}
    return Trace(count, values)


def loss(q, d):
    return radius.LEVEL * np.maximum(d - q, 0) + (1 - radius.LEVEL) * np.maximum(
        q - d, 0
    )


def stats(route, q, d):
    if not len(route):
        return None
    if q.shape != d.shape or q.shape != route.shape:
        raise ValueError("unmatched outcomes")
    radius.vector(q, len(d))
    radius.vector(d, len(d))
    covered = q >= d
    excess = np.maximum(d - q, 0)
    n, hits = assessment.groups(route, covered.astype(float))
    return dict(
        n=len(d),
        files=len(n),
        covered=int(covered.sum()),
        coverage=float(covered.mean()),
        worst_file_coverage=float(min(hits / n)),
        mean_m=float(q.mean()),
        p95_m=float(np.percentile(q, 95)),
        excess_m=float(excess.mean()),
        large=int((excess > 0.100).sum()),
        loss_m=float(loss(q, d).mean()),
    )


def results(record, trace):
    count = trace.count
    masks = dict(
        all=np.ones_like(count, dtype=bool),
        cold=count == 0,
        late=count >= 16,
        change=record.change,
        steady=~record.change,
    )
    ds = record.error
    metrics = {
        name: {key: stats(record.route[g], q[g], ds[g]) for key, g in masks.items()}
        for name, q in trace.predictions.items()
    }
    costs = {k: loss(q, ds) for k, q in trace.predictions.items()}
    pairs = {
        name: assessment.compare(costs[name], costs["adaptive"], record.route)
        for name in costs
        if name != "adaptive"
    }
    return dict(
        windows=len(ds), max_labels=int(count.max()), methods=metrics, loss_gain=pairs
    )


def decision(sites):
    checks = {}
    for part in ("grass", "gravel"):
        metrics = sites[part]["observed"]["normal"]["methods"]
        primary = metrics["adaptive"]["all"]
        checks[part] = dict(
            coverage=0.87 <= primary["coverage"] <= 0.93,
            vs_scaled=primary["loss_m"] < metrics["scaled"]["all"]["loss_m"],
            vs_rolling=primary["loss_m"] < metrics["rolling"]["all"]["loss_m"],
        )
    return dict(
        checks=checks,
        prefer_in_next_trial=all(all(c.values()) for c in checks.values()),
        prospective=False,
        hardware_approval=False,
    )
