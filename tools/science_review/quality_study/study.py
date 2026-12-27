"""Standalone synthetic trace study. No instrument or external inputs."""

import json
from pathlib import Path

import numpy as np


# Each row is a matched group: one clean signal and three corrupted copies.
CASES = ("clean", "clipping", "interruption", "stuck")
FAMILIES = (("tones", "bumps"), ("chirp", "corners"))
SPLITS = {
    # seed, number of groups, shifted
    "train": (1701, 512, False),
    "validation": (1702, 256, False),
    "matched": (1703, 256, False),
    "shifted": (1704, 512, True),
    "feature_check": (1706, 512, True),
}
ALARM_BUDGET = 0.05
RIDGE = 0.01


def signal(rng, family, hard):
    """Generate a clean trace in arbitrary units. Hard examples have real shelves."""
    shifted = family in FAMILIES[1]
    x = np.linspace(0, 1, 384 if shifted else 256)
    if family == "tones":
        y = sum(
            rng.uniform(0.3, 1) * np.sin(2 * np.pi * (rng.uniform(1, 6) * x + rng.random()))
            for _ in range(3)
        )
    elif family == "bumps":
        y = rng.uniform(-1, 1) * x
        for _ in range(6):
            y += rng.normal() * np.exp(-0.5 * ((x - rng.random()) / rng.uniform(0.02, 0.1)) ** 2)
    elif family == "chirp":
        y = np.cos(2 * np.pi * (rng.random() + x + rng.uniform(4, 12) * x**2))
        y *= np.exp(-rng.uniform(0.1, 2) * x)
    elif family == "corners":
        n = rng.integers(8, 24)
        y = np.interp(x, np.linspace(0, 1, n), rng.uniform(-1, 1, n))
    else:
        raise ValueError(f"unknown signal family: {family}")
    y = 2 * (y - y.min()) / np.ptp(y) - 1
    y += rng.normal(0, rng.uniform(0.002, 0.015) if shifted else rng.uniform(0.01, 0.03), x.size)
    if hard:
        # Coarse quantization and a legitimate narrow feature can resemble faults.
        y[rng.integers(1, x.size - 1)] += rng.choice([-1, 1]) * rng.uniform(0.12, 0.6)
        steps = rng.choice([4, 6, 8, 12] if shifted else [10, 16, 24, 32])
        y = np.rint(y * steps) / steps
    return y


def variants(rng, y, shifted):
    """Corrupt each copy independently. Keep clipping on the source value grid."""
    sign = rng.choice([-1, 1])
    z = y * sign
    fraction = rng.uniform(0.01, 0.06) if shifted else rng.uniform(0.05, 0.18)
    rail = np.sort(z)[-1 - int(fraction * y.size)]
    if rail == z.max():
        rail = z[z < rail].max()
    yield y
    yield sign * np.minimum(z, rail)
    for hold_previous in (False, True):
        width = rng.integers(2, 13) if shifted else rng.integers(6, 25)
        # Each possible start replaces at least one value, even on a shelf.
        starts = np.flatnonzero(np.diff(y) != 0 if hold_previous else y[1:] != 0) + 1
        start = rng.choice(starts[starts + width < y.size])
        copy = y.copy()
        copy[start : start + width] = y[start - 1] if hold_previous else 0
        yield copy


def features(y):
    """No sample IDs, fault locations, paired clean trace or generator parameters."""
    delta = np.abs(np.diff(y))
    starts = np.r_[0, np.flatnonzero(delta) + 1]
    lengths = np.diff(np.r_[starts, y.size])
    values = y[starts]
    rail = (values == y.min()) | (values == y.max())
    # Express run lengths relative to the average run on this trace.
    avg = y.size / starts.size
    longest = (lengths.max() - 1) / avg
    at_rail = (lengths[rail].max() - 1) / avg
    zero = (lengths[values == 0].max(initial=1) - 1) / avg
    edge = np.r_[0, delta, 0] / max(delta.mean(), 1e-12)
    left, right = edge[starts], edge[starts + lengths]
    repeated = lengths > 1
    return [
        longest,
        at_rail,
        zero,
        (lengths[rail] - 1).sum() / avg,
        repeated.sum() / y.size,
        edge.max(),
        np.maximum(left, right)[repeated].max(initial=0),
        np.minimum(left, right)[repeated].max(initial=0),
    ]


def dataset(seed, groups, shifted):
    rng = np.random.default_rng(seed)
    hard = np.arange(groups) % 4 >= 2
    rows = []
    for i in range(groups):
        y = signal(rng, FAMILIES[shifted][i % 2], hard[i])
        rows.append([features(v) for v in variants(rng, y, shifted)])
    return np.asarray(rows), hard


def fit(train):
    """Class-balanced L2 logistic regression with a free intercept."""
    x = np.log1p(train.reshape(-1, train.shape[-1]))
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-9)
    x = np.column_stack([np.ones(len(x)), (x - center) / scale])
    target = np.tile([0.0, 1.0, 1.0, 1.0], len(train))
    weight = np.where(target == 0, 3.0, 1.0)
    weight /= weight.sum()
    coef = np.zeros(x.shape[1])
    penalty = np.array([0.0] + [RIDGE] * (x.shape[1] - 1))
    for _ in range(20):
        logits = np.einsum("ij,j->i", x, coef)
        prob = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        grad = np.einsum("ij,i->j", x, weight * (prob - target)) + penalty * coef
        hessian = np.einsum("ij,ik,i->jk", x, x, weight * prob * (1 - prob))
        hessian += np.diag(penalty)
        step = np.linalg.solve(hessian, grad)
        coef -= step
        if np.max(np.abs(step)) < 1e-9:
            return center, scale, coef
    raise ArithmeticError("logistic regression did not converge")


def scores(data, model):
    center, scale, coef = model
    longest, rail, zero = (data[..., i] for i in range(3))
    return {
        "rules": np.maximum.reduce([longest / 2, rail, zero]),
        "logistic": coef[0] + np.einsum("...j,j->...", (np.log1p(data) - center) / scale, coef[1:]),
    }


def threshold(clean):
    # Strictly above this cutoff permits at most floor(0.05 * n) false alerts.
    return float(np.sort(clean)[-1 - int(ALARM_BUDGET * len(clean))])


def summarize(flags, hard):
    def rate(x):
        return {"flagged": int(x.sum()), "total": x.size, "rate": round(float(x.mean()), 6)}

    return {
        "false_alarms": rate(flags[:, 0]),
        "hard_clean_false_alarms": rate(flags[hard, 0]),
        "ordinary_clean_false_alarms": rate(flags[~hard, 0]),
        "recall": rate(flags[:, 1:]),
        "new_alert_fraction": rate(flags[:, 1:] & ~flags[:, :1]),
        "by_fault": {case: rate(flags[:, j]) for j, case in enumerate(CASES) if j},
    }


def compare(flags):
    # Resample whole matched groups so the three copies stay with their parent.
    diff = flags["logistic"].astype(float) - flags["rules"]
    rng = np.random.default_rng(1705)
    draws = rng.integers(len(diff), size=(2000, len(diff)))
    result = {}
    for name, values in (("recall", diff[:, 1:].mean(axis=1)), ("false_alarms", diff[:, 0])):
        ci = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
        result[name] = {"difference": round(float(values.mean()), 6), "ci95": ci.round(6).tolist()}
    return result


def feature_check(train, validation, full_model, cuts):
    """Secondary comparison on a fresh seed, using just the rules' three inputs."""
    restricted = fit(train[..., :3])
    cut = threshold(scores(validation[..., :3], restricted)["logistic"][:, 0])
    data, _ = dataset(*SPLITS["feature_check"])
    results = {k: s > cuts[k] for k, s in scores(data, full_model).items()}
    results["logistic_three"] = scores(data[..., :3], restricted)["logistic"] > cut
    return {
        k: {"false_alarms": int(v[:, 0].sum()), "faults_flagged": int(v[:, 1:].sum())}
        for k, v in results.items()
    }


def run():
    train, _ = dataset(*SPLITS["train"])
    model = fit(train)
    validation, _ = dataset(*SPLITS["validation"])
    calibration = scores(validation, model)
    cuts = {k: threshold(s[:, 0]) for k, s in calibration.items()}
    report = {
        "scope": "synthetic only",
        "splits": {
            k: dict(seed=s, groups=n, families=FAMILIES[shift])
            for k, (s, n, shift) in SPLITS.items()
        },
        "validation_alarm_budget": ALARM_BUDGET,
        "thresholds": {k: round(v, 9) for k, v in cuts.items()},
        "validation_false_alarms": {
            k: int((s[:, 0] > cuts[k]).sum()) for k, s in calibration.items()
        },
    }
    for split in ("matched", "shifted"):
        data, hard = dataset(*SPLITS[split])
        flags = {k: s > cuts[k] for k, s in scores(data, model).items()}
        report[split] = {k: summarize(v, hard) for k, v in flags.items()}
        report[split]["logistic_minus_rules"] = compare(flags)
    report["feature_check"] = feature_check(train, validation, model, cuts)
    return report


if __name__ == "__main__":
    Path(__file__).with_name("summary.json").write_text(
        json.dumps(run(), indent=2) + "\n", encoding="utf-8"
    )
