"""Separate gravity observations and visual pitch bias from the heading source."""

from __future__ import annotations

from collections import Counter
from math import radians, cos

import numpy as np

from .. import attitude
from ..sky import estimator, methods, sun
from . import observer

ALTERNATIVES = {
    "loose": estimator.Options(noise_deg=0.018, tilt_deg=3.2, bias_deg=0.0),
    "responsive": estimator.Options(noise_deg=0.05, tilt_deg=3.2, bias_deg=0.0),
    "world": estimator.Options(noise_deg=0.018, tilt_deg=3.2, bias_deg=0.02),
    "tight": estimator.Options(noise_deg=0.018, tilt_deg=0.8, bias_deg=0.02),
}
NAMES = (*ALTERNATIVES, "camera", "stationary")


def tangent(g):
    return observer.IDENTITY - np.outer(g, g)


def propagation(g, bias, turn, distance):
    """Predict camera gravity for R_next = R @ exp(right * bias * ds) @ turn."""
    drift = attitude.exp(-observer.RIGHT * (bias * distance))
    matrix = turn.T @ drift
    value = attitude.unit(matrix @ g)
    jac = np.eye(4)
    jac[:3, :3] = tangent(value) @ matrix
    jac[:3, 3] = turn.T @ np.cross(drift @ g, observer.RIGHT) * distance
    return value, jac


class Gravity:
    """A unit vector and a camera-fixed pitch rate per metre. No heading state."""

    def __init__(self, stamp, initial, stationary):
        self.vector = attitude.unit(initial.T @ estimator.DOWN)
        self.bias = 0.0
        self.covariance = np.zeros((4, 4))
        self.covariance[:3, :3] = radians(0.3) ** 2 * tangent(self.vector)
        self.covariance[3, 3] = radians(0.02) ** 2
        self.at = stamp
        self.quiet = 0.0
        self.stationary = stationary
        self.counts = Counter()
        self.latest = None

    def predict(self, turn, distance):
        g, a = propagation(self.vector, self.bias, turn, distance)
        self.vector = g
        self.covariance = a @ self.covariance @ a.T
        self.covariance[:3, :3] += radians(0.018) ** 2 * distance * tangent(g)
        self.covariance[3, 3] += radians(0.02 * 0.08) ** 2 * distance

    def update(self, event, rate):
        y = np.asarray(event.camera_vector)
        g = self.vector
        if g @ y < cos(radians(20)):
            self.counts["outlier_tilt"] += 1
            return
        quiet = self.stationary and self.quiet >= 1.5
        if quiet:
            self.counts["stationary"] += 1
        variance = radians(0.35 if quiet else 3.2) ** 2 + (0.03 * rate) ** 2
        h = np.zeros((3, 4))
        h[:, :3] = tangent(g)
        residual = h[:, :3] @ (y - g)
        p = self.covariance
        cross = p @ h.T
        innovation = h @ cross + variance * observer.IDENTITY
        d = float(residual @ np.linalg.solve(innovation, residual))
        if d > 9.0:
            variance *= d / 9.0
            self.counts["downweighted_tilt"] += 1
            innovation = h @ cross + variance * observer.IDENTITY
        gain = np.linalg.solve(innovation, cross.T).T
        gain *= min(
            1.0,
            radians(0.7) / max(1.0e-15, float(np.linalg.norm((gain @ residual)[:3]))),
        )
        change = gain @ residual
        corrected = g + change[:3]
        self.vector = attitude.unit(corrected)
        self.bias = float(np.clip(self.bias + change[3], -radians(0.20), radians(0.20)))
        left = np.eye(4) - gain @ h
        p_updated = left @ p @ left.T + variance * gain @ gain.T
        reset = np.eye(4)
        reset[:3, :3] = tangent(self.vector) / np.linalg.norm(corrected)
        lifted = reset @ p_updated @ reset.T
        self.covariance = 0.5 * (lifted + lifted.T)
        self.latest = event.time_us
        self.counts["tilt"] += 1

    def step(self, stamp, delta, packet):
        # The public Reader checks camera motion and event chronology before use.
        elapsed = (stamp - self.at) * 1.0e-6
        turn = attitude.log(delta[:3, :3])
        ds = float(np.linalg.norm(delta[:3, 3]))
        rate = float(np.linalg.norm(turn)) / elapsed
        if ds < 0.03 * elapsed and rate < radians(1):
            self.quiet += elapsed
        else:
            self.quiet = 0.0
        fraction = 0.0
        for event in packet:
            if event.time_us <= self.at:
                self.counts["expired_tilt"] += 1
                continue
            f = (event.time_us - self.at) / (stamp - self.at)
            self.predict(attitude.exp(turn * (f - fraction)), ds * (f - fraction))
            self.update(event, rate)
            fraction = f
        if fraction < 1.0:
            rotation = (
                delta[:3, :3] if not fraction else attitude.exp(turn * (1.0 - fraction))
            )
            self.predict(rotation, ds * (1.0 - fraction))
        self.at = stamp


class Reader:
    """Keep Steady's heading, replace tilt by an independent estimate when fresh."""

    def __init__(self, stamp, initial, method):
        if method not in NAMES:
            raise ValueError("unknown drift observer")
        self.reference = estimator.Filter(
            stamp, initial, sun.DEVON, methods.CANDIDATES["steady"]
        )
        if method in ALTERNATIVES:
            self.gravity = estimator.Filter(
                stamp, initial, sun.DEVON, ALTERNATIVES[method]
            )
        else:
            self.gravity = Gravity(stamp, initial, method == "stationary")
        self.aborted = False
        self.previous = observer.IDENTITY
        self.extra = Counter()

    def adjustment(self, stamp):
        if isinstance(self.gravity, Gravity):
            latest = self.gravity.latest
            vector = self.gravity.vector
        else:
            latest = self.gravity.age["tilt"]
            vector = self.gravity.rotation.T @ estimator.DOWN
        if latest is None or stamp - latest > observer.FRESH_US:
            return observer.IDENTITY
        desired = self.reference.rotation.T @ estimator.DOWN
        angle = observer.minimal(vector, desired)
        if np.linalg.norm(angle) > radians(3):
            self.extra["limited_steps"] += 1
        self.extra["drift_steps"] += 1
        return attitude.exp(estimator.clip_norm(angle, radians(3)))

    def step(self, stamp, delta, packet):
        if self.aborted:
            raise ValueError("aborted drift observer")
        self.aborted = True
        packet = tuple(packet)
        result = self.reference.step(stamp, delta, packet)
        self.gravity.step(stamp, delta, [e for e in packet if e.source == "tilt"])
        current = self.adjustment(stamp)
        if self.previous is not observer.IDENTITY or current is not observer.IDENTITY:
            result[:3, :3] = self.previous.T @ result[:3, :3] @ current
        self.previous = current
        self.aborted = False
        return result

    def diagnostics(self):
        return dict(
            counts=dict(self.reference.counts),
            ages_us=self.reference.ages(),
            extra=dict(self.extra),
            pending=0,
            secondary=dict(self.gravity.counts),
        )
