"""Classical, calibrated references for action-conditioned relative motion."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .actuator import Actuator, estimate
from .dataset import DT, STEPS, Query, Windows


def validate(q):
    if (
        q.commands.ndim != 3
        or q.commands.shape[1:] != (STEPS, 2)
        or q.initial.shape != (len(q.commands), 2)
        or not len(q.commands)
        or not all(
            a.dtype.kind == "f" and np.isfinite(a).all() and np.max(abs(a)) <= 100
            for a in (q.commands, q.initial)
        )
    ):
        raise ValueError(
            "expected finite batches of 40 paired wheel commands and two initial rates"
        )


def directions(yaw_rate):
    """Exact constant-twist translation basis in the starting body frame."""
    angle = DT * yaw_rate
    yaw = np.cumsum(angle, axis=1)
    mid = yaw - 0.5 * angle
    scale = DT * np.sinc(angle / (2 * np.pi))
    return np.cos(mid) * scale, np.sin(mid) * scale, yaw


def integrate(twist):
    vx, vy, omega = np.moveaxis(twist, -1, 0)
    c, s, yaw = directions(omega)
    dx = vx * c - vy * s
    dy = vx * s + vy * c
    return np.stack([np.cumsum(dx, 1), np.cumsum(dy, 1), yaw], axis=-1)


def response(q: Query, delay: int, tau: float):
    """Piecewise-constant requests with a lag in each wheel.

    Until a delayed command becomes available the previous target is assumed
    equal to the initial measured rate. Return interval means, not end values.
    """
    if type(delay) is not int or not 0 <= delay < STEPS or not 0 <= tau <= 2:
        raise ValueError("wheel lag or delay")
    if not delay and not tau:
        return q.commands
    state = q.initial.astype(float, copy=True)
    mean = np.empty(q.commands.shape, float)
    mean[:, :delay] = state[:, None]
    portion = -np.expm1(-DT / tau) if tau else 1.0
    for k in range(delay, STEPS):
        target = q.commands[:, k - delay]
        delta = (target - state) * portion
        mean[:, k] = target - delta * (tau / DT)
        state += delta
    return mean


def features(wheels, scale, nonlinear):
    # Common and differential modes. A nonlinear basis allows cross-coupling,
    # speed-dependent skid, wheel dead zones and different left/right gains.
    a = (wheels[..., 0] + wheels[..., 1]) * (0.5 / scale)
    b = (wheels[..., 1] - wheels[..., 0]) * (0.5 / scale)
    columns = [a, b]
    if nonlinear:
        columns.extend(
            [
                a * abs(a),
                a * abs(b),
                b * abs(a),
                b * abs(b),
                a * b,
                np.tanh(3 * a),
                np.tanh(3 * b),
            ]
        )
    return np.stack(columns, axis=-1)


def robust(x, y, ridge, rounds=4):
    """Huber reweighting with a ridge prior in normalized feature units."""
    eye = np.eye(x.shape[1]) * max(1e-9, ridge * len(x))
    weight = np.ones_like(y, float)
    for _ in range(rounds):
        xt = x.T * weight
        gram = np.einsum("in,nj->ij", xt, x)
        rhs = np.einsum("in,n->i", xt, y)
        beta = np.linalg.solve(gram + eye, rhs)
        if not np.isfinite(beta).all():
            raise ValueError("non-finite regression")
        r = np.abs(np.einsum("ni,i->n", x, beta) - y)
        delta = max(1e-5, 1.9 * np.median(r))
        weight = delta / np.maximum(r, delta)
    return beta


@dataclass(frozen=True)
class Reference:
    scale: float
    delay: int
    tau: float
    nonlinear: bool
    coefficients: np.ndarray
    actuator: Actuator | None = None

    def twist(self, q):
        validate(q)
        w = (
            self.actuator.predict(q)
            if self.actuator
            else response(q, self.delay, self.tau)
        )
        return self.project(w)

    def project(self, wheels):
        """Convert an already computed response into signed body velocities."""
        return np.einsum(
            "nti,ij->ntj",
            features(wheels, self.scale, self.nonlinear),
            self.coefficients,
        )

    def predict(self, q):
        return integrate(self.twist(q))


def identify(q, target, scale, delay, tau, nonlinear, ridge, actuator=None):
    """Infer body twist from endpoints, fitting turn before translation."""
    wheel = actuator.predict(q) if actuator else response(q, delay, tau)
    x = features(wheel, scale, nonlinear)
    angle = robust(x.sum(1) * DT, target[:, 2], ridge)
    cos, sin, _ = directions(np.einsum("nti,i->nt", x, angle))
    xc = np.einsum("nt,ntd->nd", cos, x)
    xs = np.einsum("nt,ntd->nd", sin, x)
    if nonlinear:
        design = np.block([[xc, -xs], [xs, xc]])
    else:
        design = np.vstack([xc, xs])
    speeds = robust(design, target[:, :2].T.ravel(), ridge)
    if nonlinear:
        forward, lateral = np.split(speeds, 2)
    else:
        forward, lateral = speeds, np.zeros_like(speeds)
    beta = np.stack([forward, lateral, angle], axis=-1)
    return Reference(scale, delay, tau, nonlinear, beta, actuator)


def fit(data: Windows, method="lag", *, ridge=None):
    """All calibration, including lag selection, uses only supplied rows."""
    if method not in ("direct", "lag", "polynomial", "bounded"):
        raise ValueError("motion model")
    q = data.query
    validate(q)
    target = data.target
    if not np.isfinite(target).all() or len(target) < 20:
        raise ValueError("insufficient observed endpoints")
    scale = max(0.1, float(np.percentile(abs(q.commands), 95)))
    pos = max(0.1, float(np.median(np.linalg.norm(target[:, :2], axis=-1))))
    yaw = max(0.1, float(np.median(abs(target[:, 2]))))
    nonlinear = method in ("polynomial", "bounded")
    if ridge is None:
        ridge = 0.0003 if nonlinear else 0.000001
    if method == "bounded":
        actuator = estimate(data)
        return identify(
            q, target, scale, actuator.delay, actuator.tau, True, ridge, actuator
        )
    candidates = (
        [(0, 0.0)]
        if method == "direct"
        else product(
            (0, 1, 2, 4, 6, 9, 12, 16, 20, 24),
            (0.0, 0.035, 0.075, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.7, 2.0),
        )
    )
    best = None
    score = np.inf
    for delay, tau in candidates:
        model = identify(q, target, scale, delay, tau, nonlinear, ridge)
        delta = model.predict(q)[:, -1] - target
        # Use continuous angle during identification so an extra turn is costly.
        objective = np.mean(
            np.linalg.norm(delta[:, :2], axis=-1) / pos + abs(delta[:, 2]) / yaw
        )
        if objective < score:
            best, score = model, objective
    if best is None:
        raise ValueError("no finite response")
    return best
