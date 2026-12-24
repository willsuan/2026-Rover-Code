"""Sensor-side inputs to the camera gate. No simulation or future state."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from wheel_localization import signals as S, model as W

MODES = ("none", "six")
OPTICAL = ("pnp", "stereo", "gyro", "direct")
EXPERTS = ("local", *OPTICAL)
COUNT = len(EXPERTS)
WIDTH = 16 + 8 + 4 * 20
LAYERS = (1, 2, 4)
CONTEXT = 1 + sum(LAYERS)


@dataclass(frozen=True)
class View:
    rates: S.Evidence
    images: np.ndarray
    quality: np.ndarray

    def __post_init__(self):
        x = self.rates
        if x.mode not in MODES:
            raise ValueError("unsupported encoder layout")
        n, t = x.omega.shape
        m, q = self.images, self.quality
        S.finite(m, (n, t, 4, 14), 1024)
        S.finite(q, (n, t, 8), 1024)
        v = m[..., 0]
        if (
            not np.isin(v, [0, 1]).all()
            or m[v == 0].any()
            or (np.abs(m[..., 1:3]) > 1.55).any()
            or (np.abs(m[..., 3]) > 0.15).any()
            or (m[..., 4:] < 0).any()
            or (q < 0).any()
            or (m[..., 5] < 12 * v).any()
            or (m[..., 6] < 8 * v).any()
            or (m[..., 5] > m[..., 4]).any()
            or (m[..., 6] > m[..., 5]).any()
            or (m[..., 4] > q[..., 6, None]).any()
            or (v[..., 3] > v[..., 2]).any()
            or (q[..., [2, 5]] > 1).any()
        ):
            raise ValueError("inconsistent image evidence")

    def until(self, t):
        return View(self.rates.until(t), self.images[:, :t], self.quality[:, :t])


@dataclass(frozen=True)
class Batch:
    mode: str
    features: np.ndarray
    valid: np.ndarray
    choices: np.ndarray
    spread: np.ndarray
    omega: np.ndarray

    def take(self, index):
        return Batch(
            self.mode,
            self.features[index],
            self.valid[index],
            self.choices[index],
            self.spread[index],
            self.omega[index],
        )

    @property
    def local(self):
        return self.choices[..., 0, :]


def prepare(v: View, local: W.Estimate):
    x = v.rates
    n, t = x.omega.shape
    m, q = (
        v.images.astype(np.float32, copy=False),
        v.quality.astype(np.float32, copy=False),
    )
    velocity = local.velocity
    spread = local.spread
    S.finite(velocity, (n, t, 2), 100)
    S.finite(spread, (n, t), 3)
    if np.min(spread) <= 0:
        raise ValueError("invalid local scale")
    valid = np.concatenate((np.ones((n, t, 1), bool), m[..., 0].astype(bool)), axis=2)
    choices = np.concatenate((velocity[..., None, :], m[..., 1:3]), axis=2)
    vx, vy = velocity[..., 0], velocity[..., 1]
    w = x.omega
    drive = x.u.mean(axis=2)
    turn = (x.u[..., 1] - x.u[..., 0]) / S.TRACK
    width = np.zeros_like(vx)
    response = drive - vx
    if x.mode == "six":
        wheels = x.wheels.reshape(n, t, 2, 3) * S.RADIUS
        width = np.ptp(wheels, axis=-1).mean(axis=2)
        response = wheels.mean((2, 3)) - vx
    camera = m[..., 1:3]
    ok = m[..., 0]
    difference = camera - velocity[..., None, :]
    # Consensus around each translation. Self-agreement contributes zero.
    pair = np.linalg.norm(camera[..., None, :] - camera[..., None, :, :], axis=-1)
    count = ok.sum(axis=-1)
    discrepancy = (np.minimum(pair, 0.3) * ok[..., None, :]).sum(axis=-1) / np.maximum(
        1, count - 1
    )[..., None]
    kin = np.stack(
        (
            np.full_like(w, float(x.mode == "six")),
            vx,
            10 * vy,
            abs(vx),
            10 * abs(vy),
            drive,
            turn,
            w,
            abs(w),
            turn - w,
            6 * response,
            8 * width,
            10 * spread,
            np.log(spread * 30),
            count * 0.25,
            5 * (drive - vx),
        ),
        axis=-1,
    )
    exposure = q / np.array([130, 16, 0.72, 130, 16, 0.72, 110, 0.12], np.float32)
    support = np.maximum(m[..., 4], 1)
    images = (
        np.stack(
            (
                ok,
                camera[..., 0],
                8 * camera[..., 1],
                30 * m[..., 3],
                m[..., 4] / 110,
                m[..., 5] / 110,
                m[..., 6] / 110,
                m[..., 7] / 8,
                5 * (1 - m[..., 5] / support),
                5 * (1 - m[..., 6] / support),
                4 * m[..., 8],
                m[..., 9],
                160 * m[..., 10],
                12 * (m[..., 11] - 1),
                m[..., 12] / 4,
                4 * m[..., 13],
                6 * difference[..., 0],
                12 * difference[..., 1],
                np.linalg.norm(difference, axis=-1) / (0.02 + spread[..., None]),
                12 * discrepancy,
            ),
            axis=-1,
        )
        * ok[..., None]
    )
    a = np.concatenate((kin, exposure, images.reshape(n, t, -1)), axis=-1)
    S.finite(a, (n, t, WIDTH), 1.0e6)
    return Batch(
        x.mode,
        a.clip(-6, 6).astype(np.float32, copy=False),
        valid,
        choices.astype(np.float32, copy=False),
        spread,
        w,
    )


def encode(view, observer):
    if observer.name != "mixed":
        raise ValueError("local observer identity")
    return prepare(view, observer(view.rates))
