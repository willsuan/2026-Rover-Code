"""Infer a mixture of side-response filters from one rolling measurement window."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from rover_dynamics.motion import integrate, sides
from rover_dynamics.observations import History, check
from .kernels import bank, HORIZON


@dataclass(frozen=True)
class Posterior:
    weight: np.ndarray  # [batch,side,mode]
    gain: np.ndarray  # [batch,side,mode]
    statistics: np.ndarray  # [batch,side,7]


def equations(actions, observed, steps):
    """Predict measured end rates anchored one or four intervals earlier."""
    w = bank().endpoint
    windows = np.lib.stride_tricks.sliding_window_view(actions, steps + 2, axis=1)
    # [case,side,time,pending + applied]
    design = np.moveaxis(windows, 2, 1)
    x = design.reshape(-1, steps + 2) @ w.control[:, steps - 1, : steps + 2].T
    x = x.reshape(*design.shape[:3], -1)
    rates = np.moveaxis(observed, 2, 1)[..., None]
    y = rates[:, :, steps + 1 :] - rates[:, :, 1:-steps] * w.initial[:, steps - 1]
    return x, y


def infer(history: History):
    history.validate()
    if len(history.actions) > 512:
        raise ValueError("batch response inference in groups of 512 or fewer")
    grid = bank()
    a = history.actions.astype(float)
    rates = sides(history.encoder.astype(float))
    # Use the same positive gain for the one- and four-step residuals.
    trials = [(*equations(a, rates, 1), 1.0), (*equations(a, rates, 4), 0.65)]
    ridge = 0.18
    num = ridge + sum(scale * (x * y).sum(2) for x, y, scale in trials)
    den = ridge + sum(scale * (x * x).sum(2) for x, _, scale in trials)
    gain = np.clip(num / den, 0.77, 1.18)
    energy = ridge * (gain - 1) ** 2
    for x, y, scale in trials:
        r = np.abs(y - x * gain[:, :, None, :])
        # A real wheel can saturate or skid. Limit the influence of
        # transients on model odds, without removing the observation.
        energy += scale * np.where(r < 0.065, r * r, 0.13 * r - 0.065**2).sum(2)
    best = energy.min(axis=2, keepdims=True)
    sigma2 = 0.018**2 + 0.06 * best
    prior = -0.5 * (
        ((grid.delay - 0.075) / 0.098) ** 2 + ((grid.tau - 0.14) / 0.138) ** 2
    )
    logit = prior - 0.5 * (energy - best) / sigma2
    weight = np.exp(logit - logit.max(-1, keepdims=True))
    weight /= weight.sum(-1, keepdims=True)

    def moments(data):
        mu = (data * weight).sum(-1)
        sigma = np.sqrt(((data - mu[..., None]) ** 2 * weight).sum(-1))
        return mu, sigma

    delay, dstd = moments(grid.delay)
    tau, tstd = moments(grid.tau)
    gain_mean, gstd = moments(gain)
    rms = np.sqrt(best[..., 0] / (18 + 15 * 0.65))
    stats = np.stack((delay, dstd, tau, tstd, gain_mean, gstd, rms), axis=-1)
    if not np.isfinite(stats).all():
        raise ValueError("invalid posterior")
    return Posterior(weight, gain, stats)


@dataclass(frozen=True)
class Forecast:
    path: np.ndarray
    twist: np.ndarray
    end: np.ndarray
    mean: np.ndarray


@dataclass(frozen=True)
class Context:
    past: np.ndarray
    control: np.ndarray  # [batch,2 taps,side,horizon,horizon]
    known: np.ndarray  # [batch,2 taps,side,horizon]
    stats: np.ndarray
    turn: np.ndarray

    def predict(self, plan):
        if (
            plan.ndim != 3
            or not 1 <= len(plan) <= 4096
            or not 1 <= plan.shape[1] <= HORIZON
            or len(self.past) not in (1, len(plan))
        ):
            raise ValueError("actuator horizon")
        n, t = plan.shape[:2]
        check("actuator plan", plan, (n, t, 2), 1.200001)
        u = plan.astype(float)
        if len(self.past) == 1:
            result = np.einsum("dsti,nis->ndst", self.control[0, :, :, :t, :t], u)
        else:
            result = np.einsum("ndsti,nis->ndst", self.control[:, :, :, :t, :t], u)
        result += self.known[:, :, :, :t]
        end, mean = np.transpose(result, (1, 0, 3, 2))
        yaw = (mean[:, :, 1] - mean[:, :, 0]) * self.turn
        twist = np.stack((0.96 * mean.mean(2), np.zeros_like(yaw), yaw), axis=-1)
        return Forecast(integrate(twist), twist, end, mean)


def condition(history: History):
    estimate = infer(history)
    grid = bank()
    u = history.actions.astype(float)
    actual = sides(history.encoder.astype(float))
    yaw = history.gyro.astype(float)
    n = len(actual)
    rate_difference = actual[:, :, 1] - actual[:, :, 0]
    p = 0.22
    turn = (
        (p * 0.63 + (yaw * rate_difference).sum(1)) / (p + (rate_difference**2).sum(1))
    ).clip(0.30, 0.86)
    projected = []
    fixed = []
    weight = estimate.weight.reshape(n * 2, -1)
    scale = (estimate.weight * estimate.gain).reshape(n * 2, -1)
    for w in (grid.endpoint, grid.average):
        initial = weight @ w.initial
        coeff = scale @ w.control.reshape(len(grid.tau), -1)
        coeff = coeff.reshape(n, 2, HORIZON, HORIZON + 2)
        constant = initial.reshape(n, 2, -1) * actual[:, -1, :, None] + np.einsum(
            "nsti,nis->nst", coeff[:, :, :, :2], u[:, -2:]
        )
        projected.append(coeff[:, :, :, 2:])
        fixed.append(constant)
    observations = np.concatenate((u, actual, yaw[..., None]), axis=-1)
    return Context(
        observations,
        np.stack(projected, axis=1),
        np.stack(fixed, axis=1),
        estimate.statistics,
        turn[:, None],
    )
