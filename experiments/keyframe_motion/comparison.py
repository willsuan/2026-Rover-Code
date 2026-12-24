"""Independent units are physical motions, including in the resampling."""

from __future__ import annotations

import numpy as np

VIEWS = ("normal", "bands", "dust", "soft")
SHIFTS = ("gap", "blind", "raised")
SEED = 631261
DRAWS = 4000


def paired(rows):
    panel = {"random": {}, "hard": {}, "ordinary": {}}
    seen = {}
    for i, row in enumerate(rows):
        k = row["physics"]
        signature = (row["motion"], row["seed"], row["draw"], row["group"])
        if seen.setdefault(k, signature) != signature:
            raise ValueError("unpaired clock or reused motion")
        views = panel[row["group"]].setdefault(k, {})
        if row["appearance"] in views:
            raise ValueError("duplicate optical condition")
        views[row["appearance"]] = i
    result = {}
    for group, records in panel.items():
        names = () if group == "ordinary" else (*VIEWS, *SHIFTS)
        required = ("normal",) if not names else (*VIEWS, "gap")
        for r in records.values():
            if set(r) not in (set(required), set(names) | set(required)):
                raise ValueError("incomplete view pairing")
        result[group] = np.array(
            [[r[k] for k in (VIEWS if names else required)] for r in records.values()]
        )
        if not len(result[group]):
            raise ValueError("missing comparison group")
        for k in names:
            idx = [r[k] for r in records.values() if k in r]
            if len(idx) != (
                len(records) // 2 if k in ("raised", "blind") else len(records)
            ):
                raise ValueError("incorrect subset size")
            result[group + "_" + k] = np.asarray(idx)[:, None]
    return result


def bootstrap(data):
    """One paired mean and percentile interval per column of motion differences."""
    n = data.shape[0]
    rng = np.random.default_rng(SEED)
    counts = np.empty((DRAWS, n))
    for i in range(0, DRAWS, 100):
        draws = rng.integers(0, n, (100, n)) + n * np.arange(100)[:, None]
        counts[i : i + 100] = np.bincount(draws.ravel(), minlength=n * 100).reshape(
            100, n
        )
    resampled = counts @ data / n
    low, high = np.quantile(resampled, [0.025, 0.975], axis=0)
    return [
        dict(mean=float(value), interval95=[float(a), float(b)])
        for value, a, b in zip(data.mean(0), low, high, strict=True)
    ]


def radius(error, idx, values, flagged):
    y = values[idx]
    d = error[idx]
    narrow = y <= 0.08
    covered = d <= y
    return dict(
        covered=int(covered.sum()),
        joint=int(covered.all(1).sum()),
        median_m=float(np.median(y)),
        p95_m=float(np.quantile(y, 0.95)),
        narrow=int(narrow.sum()),
        narrow_miss=int((narrow & (d > 0.08)).sum()),
        unflagged_narrow=int((narrow & ~flagged[idx]).sum()),
        unflagged_narrow_miss=int((narrow & (d > 0.08) & ~flagged[idx]).sum()),
    )


def summarize(end, path, idx, methods, selected, radii, evidence):
    truth = methods.index("targeted")
    chosen = methods.index(selected)
    raw = end[idx]
    ref = raw[..., truth]
    y = raw.mean(1)
    p = path[idx].mean(1)
    contrasts = np.concatenate((y - y[:, truth, None], p - p[:, truth, None]), axis=1)
    ci = bootstrap(contrasts)
    scores = {}
    for j, method in enumerate(methods):
        individual = raw[..., j]
        chosen_err = y[:, j]
        crossings = {}
        for mm in (80, 200):
            before = ref > mm / 1000
            after = individual > mm / 1000
            crossings[str(mm)] = dict(
                views=int(after.sum()),
                motions=int(after.any(1).sum()),
                new=int((after & ~before).sum()),
                removed=int((before & ~after).sum()),
            )
        scores[method] = dict(
            mean_m=float(chosen_err.mean()),
            median_m=float(np.median(chosen_err)),
            p95_m=float(np.quantile(chosen_err, 0.95)),
            worst_m=float(individual.max()),
            path_m=float(p[:, j].mean()),
            end_difference_m=ci[j],
            path_difference_m=ci[j + len(methods)],
            better=int((chosen_err < y[:, truth]).sum()),
            worse=int((chosen_err > y[:, truth]).sum()),
            beyond_mm=crossings,
        )
    return dict(
        motions=len(y),
        views=int(idx.size),
        scores=scores,
        estimates={
            k: radius(end[:, chosen], idx, v, evidence.flagged)
            for k, v in radii.items()
        },
        flags={
            k: int(getattr(evidence, k)[idx].sum())
            for k in ("last_missing", "outage", "limited", "flagged")
        },
    )


def summarize_all(rows, end, path, methods, selected, radii, evidence):
    idx = paired(rows)
    if (
        end.shape != path.shape
        or end.shape != (len(rows), len(methods))
        or not np.isfinite([end, path]).all()
        or min(end.min(), path.min()) < 0
    ):
        raise ValueError("nonfinite or mismatched errors")
    return {
        k: summarize(end, path, x, methods, selected, radii, evidence)
        for k, x in idx.items()
    }
