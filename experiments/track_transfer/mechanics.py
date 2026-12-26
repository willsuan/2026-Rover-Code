"""Identify a delayed, bounded response to the history and plan in physical units."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import recordings as rec


# lags count full 100 ms intervals. The exponential is the fraction carried
# forward at each interval, separate from the pure transport delay.
DELAYS = tuple(range(rec.HISTORY))
MEMORY = (0.0, 0.2, 0.4, 0.55, 0.7, 0.8, 0.88, 0.94)
BOUNDS = np.array([1.5, 0.6, 2.2])
NOISE = np.array([0.085, 0.05, 0.08])
RIDGE = 0.0003


def integrate(rates):
    """Predicted average increments in the frame at each interval's beginning."""
    if rates.ndim != 3 or rates.shape[2] != 3 or not np.isfinite(rates).all():
        raise ValueError("expected finite planar rates")
    end = np.cumsum(rates[:, :, 2] * rec.DT, axis=1)
    start = np.concatenate([np.zeros_like(end[:, :1]), end[:, :-1]], axis=1)
    steps = rec.local(rates[:, :, :2] * rec.DT, -start)
    return np.concatenate([np.cumsum(steps, axis=1), rec.wrap(end)[..., None]], axis=2)


def initial(q):
    """Three-tick robust speed and the latest angular evidence."""
    body = np.median(q.history[:, -3:, 2:4], axis=1)
    rate = 0.7 * q.history[:, -1, 7] + 0.3 * q.history[:, -2, 7]
    return np.clip(np.column_stack([body, rate]), -BOUNDS, BOUNDS)


def constant(q):
    return np.broadcast_to(initial(q)[:, None], (*q.control.shape[:2], 3)).copy()


def immediate(q):
    v, omega = q.control.transpose(2, 0, 1)
    return np.stack([v, np.zeros_like(v), omega], axis=2)


def equilibrium(u, nonlinear):
    v, r = u[..., 0], u[..., 1]
    if not nonlinear:
        return u
    # Preserve direction if a side clips. Different effective half widths
    # reflect the unknown relationship between steering and wheel speeds.
    cols = [v, r]
    for width in (0.3, 0.45, 0.6):
        scale = np.maximum(1.0, abs(v) + width * abs(r))
        cols.extend([v / scale, r / scale])
    scale = np.maximum(1.0, abs(v) + 0.45 * abs(r))
    x, w = v / scale, r / scale
    cols.extend([x * abs(w), x * abs(x), w * abs(x), w * abs(w), w * x])
    return np.stack(cols, axis=-1)


def delay(q, lag):
    if type(lag) is not int or lag not in DELAYS:
        raise ValueError("lag")
    if not lag:
        return q.control
    return np.concatenate([q.history[:, -lag:, :2], q.control], axis=1)[
        :, : q.control.shape[1]
    ]


def regress(x, target):
    """One robust reweighting step on training velocities, including yaw."""
    if not (x.ndim == 3 and x.shape[:2] == target.shape[:2] and target.shape[-1] == 3):
        raise ValueError("inconsistent regression dimensions")
    design = x.reshape(-1, x.shape[-1])
    y = target.reshape(-1, 3)
    scale = np.eye(x.shape[-1]) * RIDGE * len(y)
    y = np.clip(y, -BOUNDS, BOUNDS)
    weights = np.linalg.solve(design.T @ design + scale, design.T @ y)
    residual = y - design @ weights
    for channel in range(3):
        influence = NOISE[channel] / np.hypot(NOISE[channel], residual[:, channel])
        left = design.T * influence
        weights[:, channel] = np.linalg.solve(
            left @ design + scale, left @ y[:, channel]
        )
    score = np.mean(np.hypot(y - design @ weights, NOISE), axis=0)
    return weights.T, score


def decay(p, ticks):
    duration = np.arange(ticks)
    power = duration[:, None] - duration
    matrix = (1 - p) * np.where(power >= 0, p ** np.maximum(power, 0), 0)
    return matrix, p ** (duration + 1)


def design(q, effort, p):
    matrix, first = decay(p, effort.shape[1])
    smooth = matrix @ effort
    motion = first[None, :, None] * initial(q)[:, None]
    return np.concatenate([smooth, motion], axis=2)


@dataclass(frozen=True)
class Response:
    nonlinear: bool
    lag: tuple
    persistence: tuple
    weights: np.ndarray

    def __post_init__(self):
        if (
            type(self.nonlinear) is not bool
            or len(self.lag) != 3
            or len(self.persistence) != 3
            or any(type(i) is not int or i not in DELAYS for i in self.lag)
            or any(type(v) is not float or v not in MEMORY for v in self.persistence)
        ):
            raise ValueError("invalid delay or persistence")
        rec.measure(self.weights, (3, 16 if self.nonlinear else 5))
        if np.max(abs(self.weights)) > 50:
            raise ValueError("unstable fit")

    def rates(self, q):
        outputs = []
        for i in range(3):
            x = equilibrium(delay(q, self.lag[i]), self.nonlinear)
            features = design(q, x, self.persistence[i])
            outputs.append(features @ self.weights[i])
        result = np.stack(outputs, axis=2)
        return np.clip(result, -BOUNDS, BOUNDS)

    def stationary(self, u):
        features = equilibrium(u, self.nonlinear)
        return np.clip(
            features @ self.weights[:, : features.shape[-1]].T, -BOUNDS, BOUNDS
        )

    def dump(self):
        return dict(
            nonlinear=self.nonlinear,
            lag=list(self.lag),
            persistence=list(self.persistence),
            weights=self.weights.tolist(),
        )

    @classmethod
    def load(cls, record):
        if set(record) != {"nonlinear", "lag", "persistence", "weights"}:
            raise ValueError("fit schema")
        return cls(
            record["nonlinear"],
            tuple(record["lag"]),
            tuple(record["persistence"]),
            np.asarray(record["weights"], float),
        )


def fit(panel, *, nonlinear):
    if panel.split != "fit" or not panel.active:
        raise ValueError("only active training data")
    # Every fifth overlapping window still covers all phases of most maneuvers.
    subset = slice(None, None, 5)
    q = panel.request.take(subset)
    goal = panel.future[subset, :, :3]
    best = [None] * 3
    for lag in DELAYS:
        effort = equilibrium(delay(q, lag), nonlinear)
        for p in MEMORY:
            x = design(q, effort, p)
            w, score = regress(x, goal)
            for j in range(3):
                if best[j] is None or score[j] < best[j][0]:
                    best[j] = (score[j], lag, p, w[j])
    return Response(
        nonlinear,
        tuple(b[1] for b in best),
        tuple(b[2] for b in best),
        np.stack([b[3] for b in best]),
    )


def recent(q):
    v = np.median(q.history[:, -5:, 2:4], axis=1)
    r = np.median(q.history[:, -4:, 7], axis=1)
    return np.clip(np.column_stack((v, r)), -BOUNDS, BOUNDS)


def retain(q, model, weight):
    """Blend an equilibrium forecast with observed rates while commands stay stable."""
    u = q.history[:, :, :2]
    difference = np.max(np.abs(u - u[:, -1:]), axis=1)
    stable = (difference < 0.01).all(axis=1)
    now = recent(q)
    delta = now - model.stationary(u[:, -1])
    delta = np.clip(delta, [-0.25, -0.06, -0.25], [0.25, 0.06, 0.25])
    changed = np.maximum.accumulate(
        (np.abs(q.control - u[:, -1:]) > 0.01).any(axis=2), axis=1
    )
    use = stable[:, None] & ~changed
    return np.clip(
        model.rates(q) + weight * delta[:, None] * use[..., None], -BOUNDS, BOUNDS
    )


def benchmarks(q, linear, nonlinear):
    return dict(
        hold=constant(q),
        immediate=immediate(q),
        lag=linear.rates(q),
        saturated=nonlinear.rates(q),
        partial=retain(q, nonlinear, 0.5),
        retain=retain(q, nonlinear, 1.0),
    )
