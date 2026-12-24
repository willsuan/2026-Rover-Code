"""Sensor-side reduction and planar integration. No simulator import."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from rover_replay.records import natural

BLOCK = 5
DT = 0.10
RADIUS = 0.14
TRACK = 0.93
MODES = ("none", "rear", "four", "six")
VISIBLE = {"none": (), "rear": (2, 5), "four": (0, 2, 3, 5), "six": tuple(range(6))}
RATE_STD = np.array([0.04] * 6 + [0.01])
OFFSET_STD = np.array([0.012] * 6 + [0.003])
COLUMNS = 9


def finite(x, shape, bound):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != shape
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
        or np.any(np.abs(x) > bound)
    ):
        raise ValueError("sensor shape, range or samples")


def measured(rates, yaw, rng, *, fault="clean"):
    """Virtual rate channels and a separate zero-rate acquisition."""
    b, t, c = rates.shape
    if c != 6 or t < 2 or not b:
        raise ValueError("sensor count")
    finite(rates, (b, t, 6), 80.0)
    finite(yaw, (b, t), 20.0)
    v = np.concatenate((rates, yaw[..., None]), axis=2)
    bias = rng.normal(size=(b, 1, 7)) * OFFSET_STD
    # Sufficient statistic of 100 independent stationary normal samples.
    zero = bias + rng.normal(size=(b, 1, 7)) * (RATE_STD / 10)
    obs = v + bias + rng.normal(size=(b, t, 7)) * RATE_STD
    if fault == "radius":
        obs[:, :, :6] *= 1.015
    elif fault == "gyro_delay":
        obs[:, :, 6] = np.pad(obs[:, :, 6], ((0, 0), (3, 0)), mode="edge")[:, :t]
    elif fault == "yaw_drift":
        obs[:, :, 6] += 0.015
    elif fault == "flipped":
        obs[:, :, 5] *= -1
    elif fault == "skip_zero":
        zero = 0.0
    elif fault != "clean":
        raise ValueError("unknown rate fault")
    return obs - zero


def reduce(requests, corrected):
    """Exactly one more synchronized sample than completed 20 ms requests."""
    n, t, c = requests.shape
    if not n or not t or t % BLOCK or c != 2:
        raise ValueError("unaligned interval")
    finite(requests, (n, t, 2), 1.20001)
    finite(corrected, (n, t + 1, 7), 100.0)

    def mean(x):
        return x.reshape(n, t // BLOCK, BLOCK, -1).mean(2)

    return np.concatenate(
        (mean(requests), mean((corrected[:, 1:] + corrected[:, :-1]) * 0.5)), axis=2
    ).astype(np.float32)


@dataclass(frozen=True)
class Evidence:
    """Missing encoders are absent, never commanded values posing as feedback."""

    mode: str
    u: np.ndarray
    wheels: np.ndarray
    omega: np.ndarray

    def __post_init__(self):
        if self.mode not in VISIBLE or self.u.ndim != 3:
            raise ValueError("measurement layout")
        n, t, _ = self.u.shape
        if not n or not 1 <= t <= 2000:
            raise ValueError("empty or excessive length")
        finite(self.u, (n, t, 2), 1.20001)
        finite(self.wheels, (n, t, len(VISIBLE[self.mode])), 80.0)
        finite(self.omega, (n, t), 20.0)

    def mirrored(self):
        m = len(VISIBLE[self.mode]) // 2
        return Evidence(
            self.mode, self.u[..., ::-1], np.roll(self.wheels, m, axis=-1), -self.omega
        )

    def until(self, t):
        natural(t, 1, self.u.shape[1])
        return Evidence(self.mode, self.u[:, :t], self.wheels[:, :t], self.omega[:, :t])

    @classmethod
    def select(cls, raw, mode):
        if mode not in VISIBLE or raw.ndim != 3 or raw.shape[-1] != COLUMNS:
            raise ValueError("feedback selection")
        idx = [2 + j for j in VISIBLE[mode]]
        return cls(mode, raw[..., :2].copy(), raw[..., idx].copy(), raw[..., -1].copy())


def rotate(velocity, angle):
    x, y = velocity[..., 0], velocity[..., 1]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c * x - s * y, s * x + c * y), axis=-1)


def integrate(velocity, omega):
    n, t = omega.shape
    finite(velocity, (n, t, 2), 100.0)
    finite(omega, (n, t), 20.0)
    angle = omega.astype(np.float64) * DT
    end = angle.cumsum(1)
    world = rotate(velocity, end - angle / 2)
    return np.concatenate(((world * DT).cumsum(1), end[..., None]), axis=-1)


def velocity(path):
    """Training label only, from pose deltas in the block's mid-heading frame."""
    dy = np.diff(path, axis=1, prepend=np.zeros_like(path[:, :1]))
    return rotate(dy[..., :2] / DT, -path[..., 2] + dy[..., 2] / 2)


def prior_kernel():
    # A fixed two-tick queue and a 100 ms first-order time constant, averaged
    # over each block like the encoder baseline. Truncate after 1.5 seconds.
    result = []
    a = 0.0
    for i in range(15):
        total = 0.0
        for j in range(BLOCK):
            k = BLOCK * i + j
            target = float(2 <= k < 2 + BLOCK)
            old = a
            a += (-np.expm1(-0.02 / 0.10)) * (target - a)
            total += 0.5 * (old + a)
        result.append(total / BLOCK)
    return np.asarray(result, dtype=np.float32)


PRIOR = prior_kernel()


def nominal(u):
    # Causal finite convolution with zero requests before the first block.
    x = np.zeros_like(u)
    for i, v in enumerate(PRIOR[: u.shape[1]]):
        x[:, i:] += v * u[:, : u.shape[1] - i]
    return x


def sensors(x):
    if x.mode == "none":
        return nominal(x.u)[..., None]
    return x.wheels.reshape(*x.u.shape, -1) * RADIUS


def baseline(x, *, median=False):
    z = sensors(x)
    if median and x.mode != "none":
        corrected = z + (x.omega[..., None, None] * (TRACK / 2)) * np.array(
            [[1.0], [-1.0]]
        )
        forward = np.median(corrected, axis=(-1, -2))
    else:
        forward = z.mean((-1, -2))
    return np.stack((forward, np.zeros_like(forward)), axis=-1)
