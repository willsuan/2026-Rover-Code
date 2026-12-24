"""A population of short linear response filters with online system identification.

Fit all quantities on the same action history. Response variations shared
between measured and unobserved outputs can be inferred without ground-truth
position at run time. A new query always starts from the population prior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import body_increments, integrate, sides
from .observations import History, Query, PAST

# Two side rates in nominal tangential units, end yaw rate, then mean
# forward, lateral and angular velocity over the preceding interval.
MEASURED = 3
OUTPUTS = 6


def design(commands, lags):
    """Newest L,R pair followed by older pairs, omitting incomplete prefixes."""
    if type(lags) is not int or not 1 <= lags <= PAST:
        raise ValueError("lag count")
    n = commands.shape[1] - lags + 1
    return np.ascontiguousarray(
        np.concatenate([commands[:, i : i + n] for i in reversed(range(lags))], axis=2),
        dtype=float,
    )


def observed(history: History):
    return np.concatenate([sides(history.encoder), history.gyro[..., None]], axis=-1)


def training(data, lags):
    q, y = data.query, data.target
    n = q.plan.shape[1]
    x = design(np.concatenate([q.history.actions, q.plan], axis=1), lags)[:, -n:]
    fields = np.concatenate(
        [sides(y.encoder), y.velocity[..., 2:3], body_increments(y.path)], axis=2
    )
    # Mirror in the robot x-z plane. Swap side channels, negate lateral
    # and yaw components of the body motion, preserve forward speed.
    mirror_y = fields[..., [1, 0, 2, 3, 4, 5]] * np.array([1, 1, -1, 1, -1, -1])
    mirror_x = x.reshape(*x.shape[:2], lags, 2)[..., ::-1].reshape(x.shape)
    return np.concatenate([x, mirror_x]), np.concatenate([fields, mirror_y])


def products(a, b):
    return np.einsum("...ti,...tj->...ij", a, b)


def batches(data, lags, chunk=384):
    for i in range(0, len(data.query.plan), chunk):
        yield training(data.take(slice(i, i + chunk)), lags)


@dataclass(frozen=True)
class Estimate:
    path: np.ndarray
    twist: np.ndarray
    measured: np.ndarray
    context: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class Population:
    mean: np.ndarray  # [2 * lags, 6]
    modes: np.ndarray  # [2 * lags, 6, rank]
    noise: np.ndarray  # [3] regression mismatch scales

    @property
    def lags(self):
        return len(self.mean) // 2

    def validate(self):
        if (
            self.mean.shape != (2 * self.lags, OUTPUTS)
            or not 1 <= self.lags < PAST
            or self.modes.ndim != 3
            or self.modes.shape[:2] != self.mean.shape
            or not 1 <= self.modes.shape[-1] <= self.mean.size
            or self.noise.shape != (MEASURED,)
            or np.min(self.noise) <= 0
            or not all(
                z.dtype.kind == "f" and np.isfinite(z).all()
                for z in (self.mean, self.modes, self.noise)
            )
        ):
            raise ValueError("response population")

    @classmethod
    def fit(cls, data, *, lags=7, rank=24, ridge=1.5):
        if data.split != "fit" or len(data.query.plan) < 16:
            raise ValueError("fit data required")
        if (
            type(lags) is not int
            or not 1 <= lags < PAST
            or type(rank) is not int
            or not 1 <= rank <= lags * 2 * OUTPUTS
            or not 1e-5 <= ridge <= 5
        ):
            raise ValueError("population settings")
        data.query.validate()
        p = 2 * lags
        gram = np.zeros((p, p))
        cross = np.zeros((p, OUTPUTS))
        count = 0
        for x, y in batches(data, lags):
            gram += products(x, x).sum(0)
            cross += products(x, y).sum(0)
            count += len(x)
        mean = np.linalg.solve(gram + np.eye(p) * 1e-5 * count, cross)
        scatter = np.zeros((mean.size, mean.size))
        residual = np.zeros(MEASURED)
        rows = 0
        for x, y in batches(data, lags):
            error = y - np.einsum("ntp,po->nto", x, mean)
            delta = np.linalg.solve(
                products(x, x) + ridge * np.eye(p), products(x, error)
            )
            flat = delta.reshape(len(x), -1)
            scatter += np.dot(flat.T, flat)
            err = error[:, :, :MEASURED] - np.einsum(
                "ntp,npo->nto", x, delta[:, :, :MEASURED]
            )
            residual += np.square(err).sum((0, 1))
            rows += err.shape[0] * err.shape[1]
        values, vectors = np.linalg.eigh(scatter / count)
        basis = vectors[:, -rank:][:, ::-1] * np.sqrt(
            np.maximum(0, values[-rank:][::-1])
        )
        # Remove arbitrary sign flips in isolated eigenspaces.
        pivot = np.argmax(np.abs(basis), axis=0)
        basis *= np.where(basis[pivot, np.arange(rank)] < 0, -1.0, 1.0)
        result = cls(
            mean,
            basis.reshape(*mean.shape, rank),
            np.maximum(np.sqrt(residual / rows), 0.005),
        )
        result.validate()
        return result

    def infer(self, history, *, strength=4.0, adapt=True):
        """Regularized posterior mean in coefficient space from prior outputs."""
        self.validate()
        history.validate()
        if not np.isfinite(strength) or not 0.01 <= strength <= 100:
            raise ValueError("strength")
        x = design(history.actions, self.lags)
        target = observed(history)[:, self.lags - 1 :]
        residual = target - np.einsum("ntp,po->nto", x, self.mean[:, :MEASURED])
        n = len(target)
        rank = self.modes.shape[2]
        if not adapt:
            return np.zeros((n, rank)), np.sqrt(np.square(residual).mean(1))
        sensitivity = np.einsum("ntp,pom->ntom", x, self.modes[:, :MEASURED])
        a = (sensitivity / self.noise[:, None]).reshape(n, -1, rank)
        b = (residual / self.noise).reshape(n, -1, 1)
        # Fixed two-pass Huber fit limits the impact of an intermittent bad
        # observation. Never treat this as a substitute for a fault monitor.
        weighted = a
        for _ in range(2):
            lhs = products(a, weighted) + strength * np.eye(rank)
            rhs = products(weighted, b)
            z = np.linalg.solve(lhs, rhs)[:, :, 0]
            r = b[:, :, 0] - np.einsum("ni,nti->nt", z, a)
            weighted = (
                a * np.minimum(1.0, 2.5 / np.maximum(np.abs(r), 1e-10))[:, :, None]
            )
        scale = np.sqrt(
            np.mean(np.square(r.reshape(target.shape) * self.noise), axis=1)
        )
        return z, scale

    def condition(self, history: History, *, strength=4.0, adapt=True):
        z, residual = self.infer(history, strength=strength, adapt=adapt)
        coeff = self.mean + np.einsum("nm,pom->npo", z, self.modes)
        action_prefix = history.actions[:, PAST - self.lags + 1 :].copy()
        return Identified(action_prefix, coeff, z, residual)

    def predict(self, q: Query, *, strength=4.0, adapt=True):
        return self.condition(q.history, strength=strength, adapt=adapt).predict(q.plan)


@dataclass(frozen=True)
class Identified:
    prefix: np.ndarray
    coefficients: np.ndarray
    context: np.ndarray
    residual: np.ndarray

    def predict(self, plan):
        from .observations import FUTURE, TAIL, check

        if (
            plan.ndim != 3
            or not len(plan)
            or not 1 <= plan.shape[1] <= FUTURE + TAIL
            or len(self.prefix) not in (1, len(plan))
        ):
            raise ValueError("incompatible plans and local models")
        check("plan", plan, (len(plan), plan.shape[1], 2), 1.200001)
        prefix = np.broadcast_to(self.prefix, (len(plan), self.prefix.shape[1], 2))
        x = design(np.concatenate((prefix, plan), axis=1), self.prefix.shape[1] + 1)
        if len(self.prefix) == 1:
            result = np.einsum("ntp,po->nto", x, self.coefficients[0])
        else:
            result = np.einsum("ntp,npo->nto", x, self.coefficients)
        twist = result[:, :, MEASURED:]
        if not np.isfinite(result).all():
            raise ValueError("non-finite response")
        return Estimate(
            integrate(twist),
            twist,
            result[:, :, :MEASURED],
            self.context,
            self.residual,
        )
