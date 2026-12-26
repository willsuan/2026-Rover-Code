"""Score sensor identities, keeping paired starts and shared donors together."""

from __future__ import annotations
import numpy as np
from .. import corpus
from ..association import detector
from . import archive, panel

SEED = 862661
BASE = ("saliency", "paired", "dense_score")
DRAWS = 4000


def calibrate(data):
    clean = data.views["clean"]
    if not clean["supported"].all():
        raise ValueError("calibration requires complete exposures")
    return {k: detector.threshold(clean[k]) for k in archive.METHODS}


def cutoffs(levels, n):
    if set(levels) != set(archive.METHODS):
        raise ValueError("unrecognized surface checks")
    for t in levels.values():
        if t["n"] != n:
            raise ValueError("unexpected calibration count")
        detector.alarm(np.array([0.0]), np.ones(1, bool), t)
    return levels


def paired(series, draws=DRAWS):
    values = np.stack(list(series.values()), 1)
    n = len(values)
    if (
        not n
        or n % corpus.SHARD
        or not np.isfinite(values).all()
        or not 1 <= draws <= DRAWS
    ):
        raise ValueError("need complete blocks for resampling")
    grouped = values.reshape(-1, corpus.SHARD, values.shape[-1]).mean(1)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, len(grouped), (draws, len(grouped)))
    samples = grouped[ix].mean(1)
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        k: dict(delta=float(values[:, j].mean()), lo=float(low[j]), hi=float(high[j]))
        for j, k in enumerate(series)
    }


def counts(flags, mask):
    n = int(mask.sum())
    alarm = int((flags & mask).sum())
    return dict(n=n, veto=alarm, fraction=alarm / n if n else None)


def analyze(data, levels):
    tables = {}
    archive_flags = {}
    for name, view in data.views.items():
        masks = dict(
            all=np.ones_like(data.moving), moving=data.moving, quiet=~data.moving
        )
        if name in panel.CLEAN:
            masks.update(
                {
                    key: view["structure"] == i
                    for i, key in enumerate(("empty", "one", "both"))
                }
            )
        columns = {
            key: detector.alarm(view[key], view["supported"], levels[key])
            for key in archive.METHODS
        }
        tables[name] = dict(
            unsupported=int((~view["supported"]).sum()),
            methods={
                key: {k: counts(values, m) for k, m in masks.items()}
                for key, values in columns.items()
            },
        )
        archive_flags.update({f"{name}.{k}": v for k, v in columns.items()})
        if name in ("other_depth", "other_rgb", "nearest"):
            choice = columns[panel.SELECTED].astype(float)
            tables[name]["intervals"] = paired(
                {k: choice - columns[k] for k in BASE} | {"detection": choice}
            )
    clean = tables["clean"]["methods"][panel.SELECTED]["all"]["fraction"]
    block = tables["other_depth"]["intervals"]
    checks = dict(
        alarms=clean <= 0.02,
        detection=block["detection"]["delta"] > 0.40,
        saliency=block["saliency"]["lo"] > 0,
        disagreement=block["paired"]["lo"] > 0,
    )
    return dict(
        conditions=tables, checks=checks, passes=all(checks.values())
    ), archive_flags
