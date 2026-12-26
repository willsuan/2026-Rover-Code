"""Only issued requests, calibrated body gyro and scheduled stereo enter here.

Keep the adjacent optical observer at 10 Hz. Explicitly missing exposures
may start a *bounded* speed forecast. A return may correct translation once.
The independent latch disables every new correction for the rest of the run.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from ground_motion import plane
from precision_motion import direct, fusion
from rover_replay.records import natural
from visual_motion import profile, online, fusion as native
from visual_motion.reacquire import (
    accelerated,
    bundle,
    observer,
    features,
    metric,
    spectrum,
)

from . import predict as P

# First choose the source of forward speed while no adjacent pair exists.
# The second choice is a translation update at the first return only.
METHODS = {
    "hybrid": ("conditioned", "refine"),
    "incumbent": ("native", "none"),
    "forecast": ("conditioned", "none"),
    "bridge": ("native", "refine"),
    "lag": ("identified", "refine"),
    "blend": ("blend", "refine"),
    "geometric": ("native", "limited"),
    "learned": ("native", "projected_appearance"),
}
MAX_JUMP = 0.16
STATUS = {
    ".": "no_return",
    "H": "inhibited",
    "N": "disabled",
    "X": "expired",
    "O": "outside_range",
    "W": "weak",
    "I": "alignment_failed",
    "U": "unreliable",
    "D": "disagreement",
    "A": "accepted",
    "C": "capped",
}


def rotate(yaw, displacement):
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = displacement
    return np.array([c * x - s * y, s * x + c * y])


def measure(e):
    """Temporary plane projection and two independent quality requirements."""
    e.check()
    if e.blocks > P.MAXIMUM:
        return "X", np.zeros(2)
    limit = min(2.60, 0.145 * e.blocks + 0.08)
    try:
        _, adjusted = accelerated.projection(e)
        mount = profile.load()[1] if adjusted is None else adjusted
        peak = spectrum.match(metric.grids(e, mount=mount))
        if not features.accepted(peak):
            return "W", np.zeros(2)
        guide = e.prior + peak.both.shift
        if np.linalg.norm(guide) > limit:
            return "O", np.zeros(2)
        match = direct.align(
            direct.images(e.pixels[0]),
            direct.images(e.pixels[1]),
            e.rotations,
            guide,
            mount,
            fast=True,
        )
        if not fusion.reliable(match.evidence):
            return "U", np.zeros(2)
        if np.linalg.norm(match.displacement - guide) > 0.035:
            return "D", np.zeros(2)
        if np.linalg.norm(match.displacement) > limit:
            return "O", np.zeros(2)
        return "A", match.displacement - e.prior
    except (plane.Lost, np.linalg.LinAlgError):
        return "I", np.zeros(2)


def apply(source, age, edge, anchor_yaw, accumulated):
    """Correct the whole lost motion. Never double-count the forecast contribution."""
    zero = np.zeros(2)
    if source == "none":
        return "N", zero, zero
    if edge.adjustment is None:
        raise ValueError("no return observation")
    if age > P.MAXIMUM:
        return "X", zero, zero
    if edge.exposure is None:
        return "O", zero, zero
    if edge.exposure.blocks != age:
        raise ValueError("mismatched anchor clock")
    if source == "refine":
        code, local = measure(edge.exposure)
        if code != "A":
            return code, zero, zero
    else:
        action = edge.adjustment
        if source not in ("limited", "projected_appearance") or action.method != source:
            raise ValueError("different camera recovery")
        if not action.weight:
            return "W", zero, zero
        if accumulated.any():
            raise ValueError("unmodified return control has a forecast offset")
        local = np.array(action.correction)
    delta = rotate(anchor_yaw, local) - accumulated
    magnitude = float(np.linalg.norm(delta))
    if not np.isfinite(magnitude):
        raise ValueError("invalid returned displacement")
    if source == "refine" and magnitude > MAX_JUMP:
        return "C", local, delta * (MAX_JUMP / magnitude)
    return "A", local, delta


@dataclass(frozen=True)
class Step:
    pose: np.ndarray
    speed: np.ndarray
    native: np.ndarray
    supported: bool
    forecast: bool
    code: str
    measured: np.ndarray
    applied: np.ndarray


class Track:
    """A single optical clock. No terrain, contact force, path or future exposure."""

    def __init__(self, name, up, first):
        if name not in METHODS:
            raise ValueError("unknown tracking strategy")
        self._speed, self._bridge = METHODS[name]
        gate, mount = profile.load()
        self._native = online.Track("none", native.PRIMARY, mount, up, first, gate)
        kind = (
            self._bridge
            if self._bridge in ("limited", "projected_appearance")
            else "prior"
        )
        model = bundle.load() if kind == "projected_appearance" else None
        self._recovery = (
            observer.Recovery(up, first, kind, model)
            if self._bridge != "none"
            else None
        )
        self._rates = deque(maxlen=P.PAST)
        self._issued = deque(maxlen=P.PAST)
        self._valid = deque(maxlen=P.PAST)
        self._anchor = 0 if first is not None else None
        self._anchor_yaw = 0.0
        self._offset = np.zeros(2)
        self._at_anchor = self._offset.copy()
        self._forecast = None
        self._active = True
        self._next = 1
        self._failed = False

    def update(self, i, commands, rates, frame, enabled):
        if self._failed:
            raise ValueError("aborted drive")
        self._failed = True
        if (
            natural(i, 1, online.L.MAX_BLOCKS) != self._next
            or type(enabled) is not bool
            or (not self._active and enabled)
        ):
            raise ValueError("invalid receipt order or reactivated drive")
        self._active = enabled
        report = self._native.update(i, commands, None, rates, frame)
        item = report.motion
        raw = np.array([*item.velocity, item.yaw_rate], "f4")
        speed = raw.copy()
        since = i - self._anchor if self._anchor is not None else 0
        returned = since > 1 and frame is not None
        unavailable = frame is None or returned or not since
        if unavailable and not item.missing:
            raise ValueError("adjacent image supported across a missing slot")
        used = False
        code = "H" if returned else "."
        measured = np.zeros(2)
        applied = np.zeros(2)
        if enabled:
            edge = (
                self._recovery.advance(i, report, rates, frame)
                if self._recovery is not None
                else None
            )
            if (
                frame is None
                and since == 1
                and self._speed != "native"
                and P.available(np.array(self._valid, bool))
            ):
                self._forecast = P.Forecast(
                    self._speed, np.array(self._issued), np.array(self._rates)
                )
            if self._forecast is not None and 1 <= since <= P.MAXIMUM:
                if not unavailable:
                    raise ValueError("forecast would replace an adjacent image")
                speed[0] = self._forecast.advance(since, report.summary[:2], raw)
                # Use the same midpoint yaw as the native integrator.
                mid = item.pose.yaw - 0.05 * item.yaw_rate
                self._offset += rotate(
                    mid, (0.1 * (float(speed[0]) - float(raw[0])), 0.0)
                )
                used = True
            if returned:
                code, measured, applied = apply(
                    self._bridge,
                    since,
                    edge,
                    self._anchor_yaw,
                    self._offset - self._at_anchor,
                )
                self._offset += applied
        if frame is not None:
            self._anchor = i
            self._anchor_yaw = item.pose.yaw
            self._at_anchor = self._offset.copy()
        if not enabled or frame is not None or since >= P.MAXIMUM:
            self._forecast = None
        self._rates.append(raw.copy())
        self._issued.append(report.summary[:2].copy())
        self._valid.append(not item.missing)
        current = np.array([item.pose.x, item.pose.y, item.pose.yaw])
        current[:2] += self._offset
        if not np.isfinite(current).all():
            raise ValueError("invalid motion history")
        self._next += 1
        self._failed = False
        return Step(
            current, speed, raw, not item.missing, used, code, measured, applied
        )
