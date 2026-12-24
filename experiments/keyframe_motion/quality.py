"""Offline endpoint diagnostics. Input excludes all pose references and labels."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from . import design as D

STEPS = 50
FIELDS = (
    "body_distance",
    "yaw_motion",
    "yaw_peak",
    "attitude_rms",
    "attitude_peak",
    "lateral_peak",
    "turn_excitation",
    "prior_stretch",
    "images",
    "supported",
    "strong",
    "one_second",
    "longest_gap",
    "tail_gap",
    "weight_mean",
    "weight_min",
    "weight_peak",
    "weight_step",
    "offset",
    "correction_total",
    "correction_peak",
    "correction_rms",
    "peak_mean",
    "peak_min",
    "margin_mean",
    "margin_min",
    "contrast",
    "stereo_gap",
    "edge",
    "outer_gap",
    "extended",
    "step_disagreement",
    "step_peak",
    "step_rms",
    "loop_support",
    "loop_error",
    "loop_peak",
)


@dataclass(frozen=True)
class Features:
    data: np.ndarray
    last_missing: np.ndarray
    outage: np.ndarray
    limited: np.ndarray

    @property
    def flagged(self):
        return self.last_missing | self.outage | self.limited


def norm(a):
    return np.linalg.norm(a, axis=-1)


def features(signal, z, poses, mass):
    if poses.shape[1] != STEPS or poses.shape[-1] != 3:
        raise ValueError("endpoint diagnostic requires five seconds")
    prior = signal["pose"]
    body = signal["body"]
    sent = signal["delivered"][:, 1::2]
    valid = z.valid.any(-1)
    available = z.present[:, :, 0]
    short = z.valid[:, :, 0]
    k = available.sum(1).clip(1)
    s = signal["statistics"][:, 1::2, 0]
    count = np.zeros(len(poses), int)
    longest = count.copy()
    for block in valid.T:
        count = np.where(block, 0, count + 1)
        longest = np.maximum(count, longest)
    use = mass[:, :, 1:].sum(-1)
    tilt = norm(body[..., 6:8])
    distance = norm(body[..., 2:4]).sum(1) * 0.1
    offset = poses[:, 1::2, :2] - prior[:, 1::2, :2]
    corrections = norm(np.diff(offset, axis=1, prepend=np.zeros_like(offset[:, :1])))
    prev = np.concatenate((np.zeros_like(offset[:, :1]), offset), axis=1)
    predicted = (
        prev[np.arange(len(prev))[:, None], z.anchor[:, :, 0]] + z.delta[:, :, 0]
    )
    step = norm(predicted - prev[:, :-1]) * short
    loop = z.vector[..., -2]

    def average(x):
        return np.where(available, x, 0).sum(1) / k

    def minimum(x):
        return np.where(available.any(1), np.where(available, x, np.inf).min(1), 0.0)

    values = [
        distance,
        0.1 * abs(body[..., 4]).sum(1),
        abs(body[..., 4]).max(1),
        np.sqrt((tilt**2).mean(1)),
        tilt.max(1),
        abs(body[..., 3]).max(1),
        np.std(body[..., 4], axis=1),
        distance - norm(prior[:, -1, :2]),
        sent.sum(1),
        valid.sum(1),
        z.strong[:, :, 0].sum(1),
        z.valid[:, :, 1].sum(1),
        longest,
        count,
        use.mean(1),
        use.min(1),
        use.max(1),
        abs(np.diff(use, axis=1)).mean(1),
        norm(offset[:, -1]),
        corrections.sum(1),
        corrections.max(1),
        np.sqrt((corrections**2).mean(1)),
        average(s[..., 3]),
        minimum(s[..., 3]),
        average(s[..., 4]),
        minimum(s[..., 4]),
        average(s[..., 10]),
        average(s[..., 11]),
        average(s[..., 8]),
        average(norm(s[..., 32:34] - s[..., :2])),
        average(s[..., 40]),
        step.mean(1),
        step.max(1),
        np.sqrt((step**2).mean(1)),
        z.vector[..., -1].sum(1),
        loop.mean(1),
        loop.max(1),
    ]
    data = np.stack(values, axis=1)
    if data.shape != (len(prior), len(FIELDS)) or not np.isfinite(data).all():
        raise ValueError("invalid endpoint features")
    return Features(data, ~sent[:, -1], longest >= D.LAG, valid.sum(1) < 5)


@dataclass(frozen=True)
class Diagnostic:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float
    fixed_m: float
    multiplier: float

    def __post_init__(self):
        values = np.asarray([self.center, self.scale, self.weights])
        if (
            values.shape != (3, len(FIELDS))
            or not np.isfinite(values).all()
            or not np.isfinite([self.intercept, self.fixed_m, self.multiplier]).all()
            or min(self.scale) < 1.0e-5
            or min(self.fixed_m, self.multiplier) <= 0
        ):
            raise ValueError("bad endpoint diagnostic")

    def radius(self, evidence):
        x = np.clip(
            (evidence.data - np.array(self.center)) / np.array(self.scale), -4.0, 4.0
        )
        logscale = (
            np.einsum("ij,j->i", x, np.array(self.weights), optimize=False)
            + self.intercept
        )
        scale = np.exp(np.clip(logscale, np.log(0.002), np.log(2.0)))
        return {
            "fixed": np.full(len(scale), self.fixed_m),
            "scaled": self.multiplier * scale,
        }
