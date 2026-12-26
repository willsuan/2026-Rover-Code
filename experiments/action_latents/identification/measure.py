"""Evaluate paired forecast changes with the original admission decisions."""

from __future__ import annotations
import numpy as np

from .. import assessment as a, corpus
from ..augmentation import contrast
from . import memory, pad

NAMES = ("original", *memory.NAMES)
PAIRS = (
    ("task", "empty"),
    ("task", "straight"),
    ("task", "turn"),
    ("task", "entropy"),
    ("task", "original"),
    ("empty", "original"),
    ("entropy", "empty"),
    ("straight", "empty"),
    ("turn", "empty"),
)


def compare(rows, take, *, block=False, draws=4000):
    """Paired by start. Under substitution, keep partial blocks at their actual size."""
    if (
        set(rows) != set(NAMES)
        or take.dtype != bool
        or take.ndim != 1
        or not take.any()
    ):
        raise ValueError("nonempty group comparison required")
    if not block:
        return contrast.paired(
            {k: {j: a[take] for j, a in s.items()} for k, s in rows.items()},
            PAIRS,
            draws=draws,
            seed=837199,
        )
    n = len(take)
    if n % corpus.SHARD or type(draws) is not int or not 1 <= draws <= 4000:
        raise ValueError("whole shards required")
    cols = {}
    for u, v in PAIRS:
        for k in sorted(rows[u]):
            cols[(u, v, k)] = rows[u][k].astype(float) - rows[v][k]
    matrix = np.column_stack(list(cols.values()))
    if not np.isfinite(matrix).all():
        raise ValueError("invalid comparison")
    totals = (matrix * take[:, None]).reshape(-1, corpus.SHARD, matrix.shape[1]).sum(1)
    counts = take.reshape(-1, corpus.SHARD).sum(1)
    groups = len(counts)
    rng = np.random.default_rng(837199)
    idx = rng.integers(groups, size=(draws, groups))
    multiplicity = np.bincount(
        (idx + groups * np.arange(draws)[:, None]).ravel(), minlength=draws * groups
    ).reshape(draws, groups)
    sizes = multiplicity @ counts
    if not sizes.min():
        raise ValueError("a resample has no eligible rows")
    boot = (multiplicity @ totals) / sizes[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    result = {}
    for j, ((u, v, k), z) in enumerate(cols.items()):
        diff = z[take]
        result.setdefault(u + "-" + v, {})[k] = dict(
            delta=float(diff.mean()),
            lo=float(lo[j]),
            hi=float(hi[j]),
            increased=int((diff > 0).sum()),
            decreased=int((diff < 0).sum()),
        )
    return result


def calibration(data, forecasts):
    if (
        data.part != "calibration"
        or len(data) != corpus.COUNTS["calibration"]
        or set(forecasts) != set(NAMES)
    ):
        raise ValueError("calibration group required")
    return {name: a.radius_level(f, data.actual) for name, f in forecasts.items()}


def report(data, forecasts, admitted, radii):
    if (
        set(forecasts) != set(NAMES)
        or (radii is not None) != (data.part != "dev")
        or admitted.shape != data.hit.shape
        or admitted.dtype != bool
        or (admitted & ~data.guards["support"]).any()
    ):
        raise ValueError("unregistered decision rule")
    analysis, records, events = {}, {}, {}
    for name, pred in forecasts.items():
        if not np.array_equal(pred.probability, data.guards["risk"]):
            raise ValueError("the original strike probabilities must not change")
        trial = contrast.errors(pred, data.actual, data.hit)
        metrics = a.accuracy(pred, data.actual, data.hit)
        select, track = a.choices(
            pred.ranks()["endpoint"], admitted, data.actual, data.hit
        )
        d = pred.endpoints.astype(float) - data.actual[:, :, -1, :3]
        distance = np.linalg.norm(d[:, :, :2], axis=-1)
        heading = abs(a.wrapped(d[:, :, 2]))
        result = dict(accuracy=metrics, choices=select)
        for label, mask in (("rest", ~data.moving), ("moving", data.moving)):
            if mask.any():
                summary, _ = a.choices(
                    pred.ranks()["endpoint"][mask],
                    admitted[mask],
                    data.actual[mask],
                    data.hit[mask],
                )
                result[label] = dict(
                    endpoint_m=a.stats(distance[mask]),
                    yaw_rad=a.stats(heading[mask]),
                    choices=summary,
                )
        if radii is not None:
            level = radii[name]
            if level["n"] != corpus.COUNTS["calibration"]:
                raise ValueError("incorrect calibration cohort")
            result["uncertainty"], _ = a.intervals(pred, data.actual, level)
        for key in ("held", "strike", "useful", "terminal"):
            trial[key] = track[key][:, 0]
        trial["heading_rad"] = heading.mean(1)
        records[name] = trial
        events[name] = track["selected"]
        analysis[name] = result
    block = data.fault == "substitute"
    if any(
        not np.array_equal(z["held"], records["original"]["held"])
        for z in records.values()
    ):
        raise ValueError("hold set changed")
    modes = {
        "all": np.ones(len(data), bool),
        "moving": data.moving,
        "rest": ~data.moving,
    }
    statistics = {
        k: compare(records, mask, block=block)
        for k, mask in modes.items()
        if mask.any()
    }
    summary = dict(
        groups=len(data),
        moving=int(data.moving.sum()),
        models=analysis,
        paired=statistics,
        resampling="shard" if block else "start",
    )
    metrics = {k + "." + j: x for k, a0 in records.items() for j, x in a0.items()}
    return summary, events, metrics


def mechanical(data):
    if (
        data.ndim != 3
        or data.shape[1:] != (4, len(pad.COLUMNS))
        or not np.isfinite(data).all()
    ):
        raise ValueError("expected a complete pad audit")
    report = {}
    for k, name in enumerate(memory.NAMES[1:]):
        fields = {
            key: dict(**a.stats(data[:, k, i]), minimum=float(data[:, k, i].min()))
            for i, key in enumerate(pad.COLUMNS)
        }
        report[name] = dict(
            metrics=fields,
            strikes=int(np.sum(data[:, k, pad.COLUMNS.index("contact_peak_n")] > 1.0)),
            low_load_starts=int(
                np.sum(data[:, k, pad.COLUMNS.index("low_load_ticks")] > 0)
            ),
        )
    return report
