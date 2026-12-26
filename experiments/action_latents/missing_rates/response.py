"""A conditional motor response inferred from history at one decision.

All seven columns share one small latent coefficient vector. Its value can
change between histories. This is a batch smoother over the past two seconds.
The network that predicts future trajectories is entirely separate.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from rover_dynamics.observations import RADIUS, check
from rover_dynamics.response import design

TAPS = 9
RANK = 24
COLUMNS = (0, 4, 5, 6, 1, 2, 3)
FLIP = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
SIGMA = 0.0005 * 2.0 ** np.arange(7)
BIAS_SD = 0.04
# Weight on each successive rate, given five 20 ms physics blocks between
# samples. First pair starts at the fifth observation, 1.5 s before the fork.
ARC = np.zeros((3, 20))
for _i in range(3):
    ARC[_i, 4 + 5 * _i : 10 + 5 * _i] = [0.04, 0.1, 0.1, 0.1, 0.1, 0.06]
for _a in (ARC, SIGMA, FLIP):
    _a.flags.writeable = False


def lags(commands):
    n = len(commands)
    check("historical demands", commands, (n, 20, 2), 1.200001)
    # A zero prefix is an initial-rest assumption specific to this panel.
    return design(np.pad(commands, ((0, 0), (TAPS - 1, 0), (0, 0))), TAPS)


def tangential(gyro, encoder):
    n = len(gyro)
    check("historical gyro", gyro, (n, 20), 8.0)
    check("training wheel history", encoder, (n, 20, 6), 20.0)
    return np.concatenate([gyro[..., None], encoder.astype(float) * RADIUS], -1)


def increments(rates):
    """Three camera intervals in metres and radians from a rate sequence."""
    if rates.shape[-2:] != (20, 7) or not np.isfinite(rates).all():
        raise ValueError("seven historical channels required")
    return ARC @ np.stack([rates[..., 1:].mean(-1), rates[..., 0]], -1)


@dataclass(frozen=True)
class Estimate:
    rates: np.ndarray  # [20,7] yaw in rad/s followed by signed, tangential m/s
    offset: float = 0.0
    noise: float = 0.0
    supported: bool = True

    def __post_init__(self):
        if (
            self.rates.shape != (20, 7)
            or not np.isfinite(self.rates).all()
            or not np.isfinite([self.offset, self.noise]).all()
            or self.noise < 0
            or type(self.supported) is not bool
        ):
            raise ValueError("invalid reconstruction")

    @property
    def plausible(self):
        return bool(
            abs(self.rates[:, 0]).max() <= 8
            and abs(self.rates[:, 1:]).max() <= 20 * RADIUS
        )

    def signals(self):
        if not self.plausible:
            raise ValueError("estimate exceeds benchmark input limits")
        return dict(
            gyro=self.rates[:, 0].astype("<f4"),
            encoder=(self.rates[:, 1:] / RADIUS).astype("<f4"),
        )


@dataclass(frozen=True)
class Prior:
    mean: np.ndarray  # 20 x 7
    response: np.ndarray  # 20 x 7 x rank

    @property
    def arc(self):
        return increments(self.mean)

    def condition(self, gyro, *, mixture=True):
        """Marginalize a constant offset and seven alternate noise scales.

        The gyro remains an observation. Only the inferred common bias is
        removed. The estimated wheel rates use a posterior over responses.
        """
        check("yaw history", gyro, (20,), 8)
        if type(mixture) is not bool:
            raise ValueError("unknown conditioning rule")
        width = BIAS_SD if mixture else 0.0
        obs = self.response[:, 0]
        cov = obs @ obs.T + width**2
        values, vectors = np.linalg.eigh(cov)
        variances = (
            np.maximum(values, 0.0)[None]
            + (SIGMA if mixture else SIGMA[:1])[:, None] ** 2
        )
        residual = vectors.T @ (gyro - self.mean[:, 0])
        likelihood = -0.5 * (np.log(variances) + residual**2 / variances).sum(1)
        prob = np.exp(likelihood - likelihood.max())
        prob /= prob.sum()
        alpha = vectors @ (residual * (prob @ (1.0 / variances)))
        offset = float(alpha.sum() * width**2)
        y = self.mean + self.response @ (obs.T @ alpha)
        y[:, 0] = gyro.astype(float) - offset
        return Estimate(y, offset, float(prob @ SIGMA[: len(prob)]))

    def gain(self, *, angle_only=False):
        """Linear update for optical interval innovations, in interleaved order.

        Arc noise scales are assumed effective residuals, including wheel
        scrub and time discretization. They are not measurement guarantees.
        """
        dp = np.stack([self.response[:, 1:].mean(1), self.response[:, 0]], 0)
        a = (ARC @ dp).transpose(1, 0, 2).reshape(6, -1)
        sd = np.tile([0.006, 0.0025], 3)
        if angle_only:
            a = a[1::2]
            sd = sd[1::2]
        cov = a @ a.T + np.diag(sd**2)
        return self.response @ np.linalg.solve(cov, a).T

    def visual(self, innovation, *, supported):
        if not supported:
            return Estimate(self.mean, supported=False)
        if (
            type(supported) is not bool
            or innovation.shape not in ((3, 2), (3, 1))
            or not np.isfinite(innovation).all()
            or abs(innovation).max() > 0.15
        ):
            raise ValueError("invalid optical increments")
        state = (
            self.mean
            + self.gain(angle_only=innovation.shape[-1] == 1) @ innovation.ravel()
        )
        return Estimate(state)


@dataclass(frozen=True)
class Family:
    mean: np.ndarray
    modes: np.ndarray

    def __post_init__(self):
        for name, val, shape in [
            ("mean", self.mean, (2 * TAPS, 7)),
            ("basis", self.modes, (2 * TAPS, 7, RANK)),
        ]:
            check(name, val, shape, 20.0)
            if val.dtype != np.float64:
                raise ValueError("response fit requires float64")

    @classmethod
    def fit(cls, commands, gyro, encoder):
        if len(commands) < 32 or len(commands) != len(gyro):
            raise ValueError("incomplete response fit")
        u = lags(np.concatenate([commands, commands[..., ::-1]]))
        raw = tangential(gyro, encoder)
        target = np.concatenate([raw, raw[..., COLUMNS] * FLIP])
        x = u.reshape(-1, 2 * TAPS)
        m = np.linalg.solve(
            x.T @ x + 1e-7 * np.eye(2 * TAPS), x.T @ target.reshape(-1, 7)
        )
        transpose = u.transpose(0, 2, 1)
        gram = transpose @ u + 0.0002 * np.eye(2 * TAPS)
        error = target - u @ m
        delta = np.linalg.solve(gram, transpose @ error).reshape(len(u), -1)
        val, vec = np.linalg.eigh(delta.T @ delta / len(u))
        index = np.arange(len(val) - 1, len(val) - 1 - RANK, -1)
        columns = vec[:, index] * np.sqrt(np.maximum(val[index], 0))
        signs = columns[np.argmax(abs(columns), 0), np.arange(RANK)]
        columns[:, signs < 0] *= -1.0
        return cls(m, columns.reshape(2 * TAPS, 7, RANK))

    def prior(self, past):
        check("past", past, (20, 2), 1.200001)
        x = lags(past[None])[0]
        return Prior(x @ self.mean, np.einsum("tp,pcd->tcd", x, self.modes))
