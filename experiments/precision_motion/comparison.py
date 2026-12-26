"""Whole-motion comparisons and simultaneous uncertainty checks in simulation."""

from __future__ import annotations

import numpy as np

from keyframe_motion import comparison as earlier
from . import panels, radius

MAIN = ("hard", "random", "ordinary")
SHIFTS = tuple(g + "_" + v for g in MAIN[:2] for v in panels.EXTRA[:-1])


def intervals(error, radii, idx):
    d = error[idx]
    if set(radii) != set(radius.METHODS):
        raise ValueError("missing radius comparison")
    result = {}
    for name, values in radii.items():
        if (
            values.shape != error.shape
            or not np.isfinite(values).all()
            or values.min() <= 0.0
        ):
            raise ValueError("invalid trajectory radius")
        r = values[idx]
        misses = d > r
        narrow = r <= 0.080
        unsafe = narrow & (d > 0.080)
        result[name] = dict(
            simultaneous=int((~misses).all((1, 2)).sum()),
            views_covered=int((~misses).all(-1).sum()),
            samples=d.size,
            missed=int(misses.sum()),
            mean_m=float(r.mean()),
            median_m=float(np.median(r)),
            p95_m=float(np.quantile(r, 0.95)),
            max_m=float(r.max()),
            narrow=int(narrow.sum()),
            narrow_miss=int(unsafe.sum()),
            end_covered=int((~misses[..., -1]).sum()),
            end_narrow=int(narrow[..., -1].sum()),
            end_narrow_miss=int(unsafe[..., -1].sum()),
        )
    return result


def summarize(errors, methods, selected, groups, radii):
    if (
        errors.ndim != 3
        or errors.shape[1:] != (radius.STEPS, len(methods))
        or len(set(methods)) != len(methods)
        or "targeted" not in methods
        or selected not in methods
        or not np.isfinite(errors).all()
        or errors.min() < 0
    ):
        raise ValueError("invalid pose comparison")
    end, path = errors[:, -1], errors.mean(1)
    ref = methods.index("targeted")
    choice = methods.index(selected)
    scores = {}
    for name, indices in groups.items():
        if (
            indices.ndim != 2
            or indices.dtype.kind not in "iu"
            or indices.size == 0
            or indices.min() < 0
            or indices.max() >= len(errors)
            or indices.size != len(np.unique(indices))
        ):
            raise ValueError("invalid group indices")
        d = end[indices]
        # Average the four presentations of a physical drive *before* resampling.
        motion = d.mean(1)
        trajectory = path[indices].mean(1)
        intervals95 = earlier.bootstrap(
            np.concatenate(
                [
                    motion - motion[:, ref, None],
                    trajectory - trajectory[:, ref, None],
                ],
                axis=1,
            )
        )
        odd = errors[indices, ::2].mean((0, 1, 2))
        even = errors[indices, 1::2].mean((0, 1, 2))
        rows = {}
        for i, method in enumerate(methods):
            crossings = {}
            for mm in (80, 200):
                before = d[..., ref] > mm / 1000
                after = d[..., i] > mm / 1000
                crossings[str(mm)] = dict(
                    views=int(after.sum()),
                    motions=int(after.any(1).sum()),
                    new=int((after & ~before).sum()),
                    removed=int((before & ~after).sum()),
                )
            rows[method] = dict(
                mean_m=float(motion[:, i].mean()),
                median_m=float(np.median(motion[:, i])),
                p95_m=float(np.quantile(motion[:, i], 0.95)),
                worst_m=float(d[..., i].max()),
                path_m=float(trajectory[:, i].mean()),
                between_m=float(odd[i]),
                boundary_m=float(even[i]),
                end_difference_m=intervals95[i],
                path_difference_m=intervals95[i + len(methods)],
                better=int((motion[:, i] < motion[:, ref]).sum()),
                worse=int((motion[:, i] > motion[:, ref]).sum()),
                beyond_mm=crossings,
            )
        scores[name] = dict(
            motions=len(indices),
            views=indices.size,
            scores=rows,
            radii=intervals(errors[..., choice], radii, indices),
        )
    return scores


def decision(summary, selected):
    def change(group, key="end_difference_m"):
        return summary[group]["scores"][selected][key]

    primary = change("hard")
    mounts = {k: change(k)["mean"] for k in SHIFTS}
    limits = [k for k, v in mounts.items() if v > 0.005]
    criteria = dict(
        primary_below_zero=primary["interval95"][1] < 0,
        outage_improved=change("hard_gap")["mean"] < 0,
        **{k + "_within_margin": change(k)["mean"] <= 0.002 for k in MAIN[1:]},
        **{
            k + "_path_within_margin": change(k, "path_difference_m")["mean"] <= 0.002
            for k in MAIN
        },
    )
    coverage = {
        k: summary[k]["radii"]["recurrent"]["simultaneous"] / summary[k]["motions"]
        for k in (*MAIN, "hard_gap")
    }
    narrower = {}
    for k in MAIN:
        r = summary[k]["radii"]
        narrower[k] = r["recurrent"]["mean_m"] < min(
            r[x]["mean_m"] for x in ("elapsed", "fixed")
        )
    return dict(
        primary=primary,
        criteria=criteria,
        accuracy_pass=all(criteria.values()),
        mount_increases_m=mounts,
        mount_limitations=limits,
        radius_coverage=coverage,
        radius_narrower=narrower,
        radius_pass=min(coverage.values()) >= 0.95 and all(narrower.values()),
    )
