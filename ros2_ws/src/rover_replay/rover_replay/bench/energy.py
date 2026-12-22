"""Power integration and peak demand over arbitrary recorded windows."""

from __future__ import annotations
import numpy as np

from ..records import finite


class PowerTrace:
    """Model measured wattage as linear between data points, in elapsed seconds."""

    def __init__(self, time_s, watts):
        t = np.array(time_s, dtype=float, copy=True)
        p = np.array(watts, dtype=float, copy=True)
        if (
            t.ndim != 1
            or p.shape != t.shape
            or len(t) < 2
            or not np.isfinite(t).all()
            or not np.isfinite(p).all()
            or np.any(np.diff(t) <= 0)
            or t[0] < 0
            or min(p) < 0
        ):
            raise ValueError("invalid power series")
        self.t = t - t[0]
        self.p = p
        self.m = np.diff(p) / np.diff(self.t)
        self.e = np.r_[0.0, np.cumsum((p[1:] + p[:-1]) * 0.5 * np.diff(self.t))]
        if not np.isfinite(self.e).all() or not np.isfinite(self.m).all():
            raise ValueError("power_range")

    @property
    def watt_hours(self):
        return float(self.e[-1] / 3600.0)

    def integral(self, t):
        a = np.asarray(t)
        k = np.clip(np.searchsorted(self.t, a, side="right") - 1, 0, len(self.t) - 2)
        dt = a - self.t[k]
        return self.e[k] + dt * (self.p[k] + 0.5 * dt * self.m[k])

    def peak(self, seconds):
        """Find the maximum mean over every complete sliding window.

        Between consecutive breakpoints of P(t) and P(t + window), the
        derivative of integrated demand is linear. Evaluate both endpoints
        and all positive-to-negative zero crossings, including sub-sample
        peaks that an endpoint-only search would miss.
        """
        if not finite(seconds) or not 0 < seconds <= self.t[-1]:
            raise ValueError("incomplete_window")
        end = self.t[-1] - seconds
        x = np.unique(
            np.r_[self.t[self.t <= end], self.t[self.t >= seconds] - seconds, 0.0, end]
        )
        d = np.interp(x + seconds, self.t, self.p) - np.interp(x, self.t, self.p)
        k = np.flatnonzero((d[:-1] > 0.0) & (d[1:] < 0.0))
        roots = x[k] + np.diff(x)[k] * d[k] / (d[k] - d[k + 1])
        pts = np.r_[x, roots]
        means = (self.integral(pts + seconds) - self.integral(pts)) / seconds
        i = int(np.argmax(means))
        return dict(window_s=seconds, start_s=float(pts[i]), mean_w=float(means[i]))


def time_quantile(times, values, q):
    """Left-held sample quantile, weighted by the interval to the next sample."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        times.ndim != 1
        or times.shape != values.shape
        or len(times) < 2
        or not finite(q)
        or not 0 < q <= 1
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("quantile_input")
    index = np.argsort(values[:-1], kind="stable")
    t = np.cumsum(np.diff(times)[index])
    return float(values[index[np.searchsorted(t, q * t[-1])]])
