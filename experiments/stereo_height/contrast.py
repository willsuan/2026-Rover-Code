"""Scene-paired intervals for aggregate rates and paired appearance changes."""

from __future__ import annotations

import numpy as np

RATES = dict(
    iou=(0, 1),
    recall=(0, 2),
    precision=(0, 3),
    flat_alarm=(5, 6),
    edge=(7, 8),
    far=(9, 10),
)
COMPARISONS = (
    ("agreement", "depth"),
    ("agreement", "reduced"),
    ("agreement", "tuned"),
    ("depth", "frozen"),
    ("depth", "reduced"),
    ("depth", "tuned"),
    ("frozen", "tuned"),
)


def draws(rows, samples):
    """Resample scenes, including all methods, appearances and cells as a unit."""
    n = len(rows[0])
    if not n or any(
        x.shape != (n, 11) or not np.isfinite(x).all() or (x < 0).any() for x in rows
    ):
        raise ValueError("metric counts")
    y = np.stack(rows, axis=1).astype(float)
    out = np.empty((samples + 1, len(rows), 11))
    out[0] = y.sum(0)
    rng = np.random.default_rng(459613)
    for i in range(1, samples + 1, 128):
        m = min(samples + 1 - i, 128)
        index = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        counts = np.bincount(index.ravel(), minlength=m * n).reshape(m, n)
        out[i : i + m] = (counts @ y.reshape(n, -1)).reshape(m, len(rows), 11)
    for k, (a, b) in RATES.items():
        yield (
            k,
            np.divide(
                out[:, :, a],
                out[:, :, b],
                out=np.full(out.shape[:2], np.nan),
                where=out[:, :, b] > 0,
            ),
        )


def estimate(vector):
    return dict(
        value=float(vector[0]) if np.isfinite(vector[0]) else None,
        interval95=np.quantile(vector[1:], [0.025, 0.975]).tolist()
        if np.isfinite(vector[1:]).all()
        else None,
    )


def paired(rows, *, baseline=None, samples=4000):
    """When a layout repeats, also compare each method and the main gap to its original."""
    names = list(rows)
    observations = list(rows.values())
    if baseline is not None:
        n = len(observations[0])
        for k in names:
            before = baseline[k][:n]
            if not np.array_equal(before[:, [2, 6, 8, 10]], rows[k][:, [2, 6, 8, 10]]):
                raise ValueError("different terrain denominators")
            observations.append(before)
    results = {}
    for metric, values in draws(observations, samples):
        for left, right in COMPARISONS:
            delta = values[:, names.index(left)] - values[:, names.index(right)]
            results[f"{left}_vs_{right}.{metric}"] = estimate(delta)
        if baseline is not None:
            shift = values[:, : len(names)] - values[:, len(names) :]
            for j, k in enumerate(names):
                results[f"{k}_vs_original.{metric}"] = estimate(shift[:, j])
            gap = shift[:, names.index("agreement")] - shift[:, names.index("depth")]
            results[f"change_in_gap.{metric}"] = estimate(gap)
    return results
