"""Reconcile every decision with retrospective, explicit eligibility masks."""

from __future__ import annotations
import numpy as np

from . import monitor
from .replay import REPORTS


def quantile(scores):
    """Nearest upper order statistic of scores with four extra units."""
    extended = np.r_[np.ones(4), scores[-32:]]
    return np.quantile(extended, 0.9, method="higher")


def audit(record, prior, treatment, trace):
    delay, stride = REPORTS[treatment]
    n = len(record.start)
    if set(trace.predictions) != set(monitor.METHODS) or trace.count.shape != (n,):
        raise ValueError("missing trace")
    index = np.arange(n)
    calls = 0
    for ri in np.unique(record.route):
        rows = index[record.route == ri]
        eligible = rows[::stride] if stride else rows[:0]
        checked_tracking = []
        for i in rows:
            selected = eligible[(record.end[eligible] + delay) < record.start[i]]
            if len(selected) != trace.count[i] or (selected >= i).any():
                raise ValueError("feedback timing")
            rolling = record.fixed
            disagreement = record.scaled[i]
            adaptive = prior[i]
            if len(selected):
                residual = record.error[selected]
                rolling = np.clip(
                    quantile(residual / record.fixed) * record.fixed, 0.020, 2.0
                )
                ratio = quantile(residual / record.scaled[selected])
                disagreement = np.clip(
                    disagreement * np.clip(ratio, 0.5, 4.0), 0.020, 2.0
                )
                ratio = quantile(residual / prior[selected])
                adaptive = np.clip(adaptive * np.clip(ratio, 0.5, 4.0), 0.020, 2.0)
            # Recompute from the start of the file, using only the earlier
            # thresholds already checked on their own issue clocks.
            q = np.clip(record.fixed, 0.02, 2.0)
            for j in selected:
                miss = record.error[j] > checked_tracking[j - rows[0]]
                q = min(2.0, max(0.02, q + 0.05 * (float(miss) - (1.0 - 0.90))))
            checked_tracking.append(q)
            expected = dict(
                fixed=record.fixed,
                scaled=record.scaled[i],
                tracking=q,
                rolling=rolling,
                disagreement=disagreement,
                conditional=prior[i],
                adaptive=adaptive,
            )
            for name, value in expected.items():
                observed = trace.predictions[name][i]
                if not np.isfinite(observed) or abs(observed - value) > 1.0e-12:
                    raise ValueError("inconsistent " + name + " radius")
                calls += 1
    return calls
