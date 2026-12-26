"""Compare endpoint planners with paired resampling over complete scenes."""

from __future__ import annotations

import numpy as np
from .. import assessment as a, screening


def errors(pred, actual, hit):
    """Two scores per scene. Preserve the correlation among the seven proposals."""
    a.check_physical(pred, actual)
    if hit.shape != pred.probability.shape or hit.dtype != np.bool_:
        raise ValueError("incomplete strike labels")
    delta = pred.state[:, :, -1, :2].astype(float) - actual[:, :, -1, :2]
    return {
        "endpoint_m": np.linalg.norm(delta, axis=-1).mean(axis=1),
        "brier": np.square(pred.probability.astype(float) - hit).mean(axis=1),
    }


def paired(records, comparisons, *, draws=4000, seed=735113):
    """Candidate minus reference, positive means a higher rate or a higher error."""
    if (
        not records
        or not comparisons
        or len(comparisons) != len(set(comparisons))
        or type(draws) is not int
        or not 0 < draws <= 10000
    ):
        raise ValueError("paired evidence required")
    columns = {}
    n = None
    for proposed, reference in comparisons:
        if proposed == reference or not {proposed, reference} <= set(records):
            raise ValueError("unknown comparison")
        x, y = records[proposed], records[reference]
        if not x or set(x) != set(y):
            raise ValueError("mismatched metrics")
        for key in sorted(x):
            for v in (x[key], y[key]):
                if (
                    not isinstance(v, np.ndarray)
                    or v.ndim != 1
                    or not len(v)
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("per-scene metric required")
                if n is None:
                    n = len(v)
                if len(v) != n:
                    raise ValueError("mismatched starts")
            columns[proposed, reference, key] = x[key].astype(float) - y[key].astype(
                float
            )
    matrix = np.column_stack(list(columns.values()))
    # Use counts rather than materializing a draws x scenes x metrics cube.
    generator = np.random.default_rng(seed)
    samples = []
    for first in range(0, draws, 64):
        rows = min(64, draws - first)
        indices = generator.integers(n, size=(rows, n))
        counts = np.bincount(
            (indices + n * np.arange(rows)[:, None]).ravel(), minlength=rows * n
        )
        samples.append(counts.reshape(rows, n).astype(float) @ matrix / n)
    quantiles = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    result = {}
    for i, ((u, v, k), values) in enumerate(columns.items()):
        result.setdefault(f"{u}-{v}", {})[k] = dict(
            delta=float(values.mean()),
            lo=float(quantiles[0, i]),
            hi=float(quantiles[1, i]),
            increased=int((values > 0).sum()),
            decreased=int((values < 0).sum()),
        )
    return result


def endpoints(models, geometry, support, actual, hit, calibration=None):
    """Score all requests including refusals. The dev pass is support-only."""
    report, trace, records = {}, {}, {}
    for name, pred in models.items():
        pred.check(len(hit))
        admitted = (
            support
            if calibration is None
            else screening.masks(pred, geometry, support, calibration, name, 1)[
                "guarded"
            ]
        )
        if (admitted & ~support).any():
            raise ValueError("lost geometric support condition")
        summary, events = a.choices(pred.ranks()["endpoint"], admitted, actual, hit)
        trace[name + ".allow"] = admitted
        trace[name + ".selected"] = events["selected"].astype("i1")
        metrics = errors(pred, actual, hit)
        metrics.update(
            {key: events[key][:, 0] for key in ("held", "terminal", "useful", "strike")}
        )
        records[name] = metrics
        report[name] = dict(accuracy=a.accuracy(pred, actual, hit), decisions=summary)
        if calibration is not None:
            report[name]["uncertainty"] = a.intervals(
                pred, actual, calibration["models"][name]["radius"]
            )[0]
    return report, trace, records


def better(result):
    return (
        result["useful"]["lo"] > 0
        and result["strike"]["delta"] <= 0
        and result["held"]["delta"] <= 0
    )
