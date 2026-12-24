"""Bounded differential drive and a fitted first-order body response.

The command signal is held for one 50 ms interval at a time. Each channel has
one pure delay and a fitted time constant. All equations are in SI units.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .data import DT, STEPS, Request, check_array, wrap

# Prior, then sizes of the permitted changes per standard unit of the penalty.
# A zero vector represents low-pass ideal kinematics with no lateral speed.
PRIOR = np.array([0.16, 0.16, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
SCALE = np.array(
    [1.0, 1.0, 0.4, 0.4, 0.5, 0.35, 0.35, 0.5, 0.35, 0.35, 0.12, 0.20, 0.20]
)
SIZE = len(SCALE)
DELAYS = (0, 1, 2, 4, 6, 8, 10, 12, 16, 20)
BOUND = 2.5
EPOCHS = 15
EPS = 5.0e-5
PENALTY = 2.0e-5
ROBUST = 0.04


def demand(q: Request):
    r = q.robot
    limit = r.side
    wheels = np.clip(q.plan.astype(float), -limit, limit) * r.radius
    forward = np.clip(wheels.mean(2), -r.speed, r.speed)
    spin = np.clip((wheels[:, :, 1] - wheels[:, :, 0]) / r.width, -r.turn, r.turn)
    return forward, spin


def initial(q):
    r = q.robot
    speed = np.clip(
        q.wheels.astype(float) * r.radius, -r.speed * 1.5, r.speed * 1.5
    ).mean(1)
    turn = np.clip(q.turn.astype(float), -1.5 * r.turn, 1.5 * r.turn)
    return speed, turn


def integrate(twist):
    """Exponential of an interval-constant planar body twist."""
    yaw = twist[..., 2] * DT
    end = np.cumsum(yaw, axis=-1)
    mid = end - 0.5 * yaw
    factor = DT * np.sinc(yaw / (2 * np.pi))
    c, s = np.cos(mid) * factor, np.sin(mid) * factor
    dx = c * twist[..., 0] - s * twist[..., 1]
    dy = s * twist[..., 0] + c * twist[..., 1]
    return np.stack([np.cumsum(dx, axis=-1), np.cumsum(dy, axis=-1), end], axis=-1)


def ideal(q):
    v, w = demand(q)
    return integrate(np.stack([v, np.zeros_like(v), w], axis=2))


def response(goal, start, tau, delay):
    """Analytic average velocity during each interval, including lag."""
    n, t = goal.shape[-2:]
    lead = goal.shape[:-2]
    hold = min(delay, t)
    if hold:
        goal = np.concatenate(
            [
                np.broadcast_to(start[..., None], (*lead, n, hold)),
                goal[..., : t - hold],
            ],
            axis=-1,
        )
    alpha = np.exp(-DT / tau)
    mean = tau * (-np.expm1(-DT / tau)) / DT
    # Compute all changes from a common nominal start. The causal convolution
    # kernel has zero support above the diagonal.
    k = np.arange(t)
    dt = k[:, None] - k
    weight = np.where(
        dt == 0,
        1 - mean,
        np.where(
            dt > 0, mean * (1 - alpha) * np.power(alpha, np.maximum(0, dt - 1)), 0.0
        ),
    )
    return start[..., None] + (goal - start[..., None]) @ weight.swapaxes(-1, -2)


@dataclass(frozen=True)
class Signals:
    vehicle: str
    v: np.ndarray
    w: np.ndarray
    av: np.ndarray
    aw: np.ndarray
    start: np.ndarray
    spin: np.ndarray
    speed: float
    turn: float
    width: float

    @classmethod
    def build(cls, q):
        v, w = demand(q)
        start, spin = initial(q)
        r = q.robot
        return cls(
            q.vehicle,
            v,
            w,
            abs(v / r.speed),
            abs(w / r.turn),
            start,
            spin,
            r.speed,
            r.turn,
            r.width,
        )

    def velocity(self, params, delay):
        u = PRIOR + params * SCALE
        p = np.moveaxis(u, -1, 0)[..., None, None]
        v = self.v * (p[4] + p[5] * self.av + p[6] * self.aw)
        w = (
            self.w * (p[7] + p[8] * self.aw + p[9] * self.av)
            + self.v / self.speed * p[10] * self.turn
        )
        v = np.clip(v, -1.5 * self.speed, 1.5 * self.speed)
        w = np.clip(w, -1.5 * self.turn, 1.5 * self.turn)
        tv = PRIOR[0] * np.exp(u[..., 0, None, None] - PRIOR[0])
        tw = PRIOR[1] * np.exp(u[..., 1, None, None] - PRIOR[1])
        f = response(v, p[2, ..., 0] * self.start, tv, delay)
        omega = response(w, p[3, ..., 0] * self.spin, tw, delay)
        side = omega * (self.width * p[11] + p[12] * f / self.turn)
        return np.stack([f, side, omega], axis=-1)


@dataclass(frozen=True)
class Identified:
    vehicle: str
    delay: int
    parameters: np.ndarray

    def __post_init__(self):
        check_array(self.parameters, (SIZE,))
        if (
            type(self.delay) is not int
            or self.delay not in DELAYS
            or np.abs(self.parameters).max() > BOUND
        ):
            raise ValueError("invalid calibrated response")

    def velocity(self, q):
        if self.vehicle != q.vehicle:
            raise ValueError("platform mismatch")
        return Signals.build(q).velocity(self.parameters, self.delay)

    def predict(self, q):
        return integrate(self.velocity(q))

    def document(self):
        return dict(
            vehicle=self.vehicle, delay=self.delay, parameters=self.parameters.tolist()
        )

    @classmethod
    def restore(cls, item):
        return cls(
            item["vehicle"], item["delay"], np.asarray(item["parameters"], dtype=float)
        )


def residual(x, delay, signals, reference):
    # Oversample the endpoint to match the objective, while retaining curvature.
    ticks = (9, 19, 29, 39, 39, 39)
    p = integrate(signals.velocity(x, delay))[..., ticks, :] - reference[:, ticks, :]
    p[..., 2] = wrap(p[..., 2]) * (signals.width / 2)
    return p / (STEPS * DT * signals.speed)


def cost(errors, x):
    s = np.sum(errors**2, axis=-1)
    rho = 2 * ROBUST**2 * (np.sqrt(1 + s / ROBUST**2) - 1)
    return float(rho.mean() + PENALTY * (x @ x))


def solve(signals, target, delay):
    """Robust damped Gauss-Newton, one finite-difference column per parameter."""
    x = np.zeros(SIZE)
    e = residual(x, delay, signals, target)
    best = cost(e, x)
    damping = 1.0e-4
    for _ in range(EPOCHS):
        probe = x + EPS * np.eye(SIZE)
        diff = residual(probe, delay, signals, target) - e
        derivative = diff.reshape(SIZE, -1) / EPS
        weights = (1 + np.sum(e**2, axis=-1) / ROBUST**2) ** (-0.5)
        weighted = derivative * np.repeat(weights.reshape(-1), 3) / weights.size
        h = weighted @ derivative.T
        g = weighted @ e.reshape(-1)
        accepted = False
        for _ in range(7):
            matrix = h + (PENALTY + damping) * np.eye(SIZE)
            step = np.linalg.solve(matrix, g + PENALTY * x)
            trial = np.clip(x - step, -BOUND, BOUND)
            error = residual(trial, delay, signals, target)
            loss = cost(error, trial)
            if loss < best:
                best, e, x = loss, error, trial
                damping = max(1.0e-9, damping * 0.3)
                accepted = True
                break
            damping *= 5
        if not accepted or np.linalg.norm(step) < 1.0e-5:
            break
    return best, Identified(signals.vehicle, delay, x)


def fit(panel):
    if panel.split != "fit":
        raise ValueError("only fit records are eligible")
    signals = Signals.build(panel.request)
    trials = [solve(signals, panel.target, d) for d in DELAYS]
    value, model = min(trials, key=lambda item: item[0])
    if not np.isfinite(value):
        raise ValueError("nonfinite loss")
    return model, [v for v, _ in trials]
