"""Synthetic demand cuts. No real actuator, clock, or closed-loop resume."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_dynamics.run import Motor, PERIOD_MS
from stop_replay.recorder import Recorder, THRESHOLD_N

from . import warning


DELAYS = (0, 100, 200, 400)
CONTROLS = {
    **{f"delay_{d}": ("twist", d) for d in DELAYS},
    "confirmed": ("confirmed", 0),
}


def schedule(alerts):
    """The first alert fixes the demand cut before any force measurement."""
    result = {}
    for name, (rule, delay) in CONTROLS.items():
        t = alerts[rule]
        if t is not None and (type(t) is not int or t < 0 or t % warning.INTERVAL_MS):
            raise ValueError("invalid alarm time")
        result[name] = None if t is None else t + delay
    if result["confirmed"] is not None and (
        result["delay_200"] is None or result["confirmed"] < result["delay_200"]
    ):
        raise ValueError("confirmation without prior signal")
    return result


def request_copy(commands, cut_ms):
    if (
        type(cut_ms) is not int
        or cut_ms % PERIOD_MS
        or not 0 <= cut_ms < len(commands) * PERIOD_MS
    ):
        raise ValueError("unaligned or out-of-range intervention")
    altered = commands.copy()
    altered[cut_ms // PERIOD_MS :] = 0.0
    return altered


def check_prefix(baseline, result, i):
    # Include the endpoint solve of the last shared 20 ms interval.
    same = (
        (baseline.trace.commands[:i], result.trace.commands[:i]),
        (baseline.trace.qpos[: i + 1], result.trace.qpos[: i + 1]),
        (baseline.trace.pose[: i + 1], result.trace.pose[: i + 1]),
        (baseline.servo[:i], result.servo[:i]),
        (baseline.contact.peak[:i], result.contact.peak[:i]),
    )
    if (
        any(not np.array_equal(a, b) for a, b in same)
        or result.trace.commands[i:].any()
    ):
        raise ValueError("altered prefix or nonzero post-cut demand")


def unsettled(twist):
    return bool(
        np.linalg.norm(twist[-10:, :2], axis=1).max() > 0.025
        or np.abs(twist[-10:, 2]).max() > 0.04
    )


@dataclass(frozen=True)
class Trial:
    cut_ms: int
    changed: bool
    recording: object
    model: object

    def measure(self):
        i = self.cut_ms // PERIOD_MS
        log = self.recording
        contact = log.contact.describe(self.model)
        delta = np.diff(log.trace.pose[i:, :2], axis=0)
        return dict(
            cut_ms=self.cut_ms,
            key=log.key,
            changed=self.changed,
            first_ms=contact["first_ms"],
            geometry=contact["geometry"],
            peak_n=contact["peak_n"],
            prefix_strike=bool((log.contact.peak[:i] > THRESHOLD_N).any()),
            travel_after_m=float(np.linalg.norm(delta, axis=1).sum()),
            unsettled=unsettled(log.trace.twist),
        )


def interventions(course, raw, schedule):
    """Re-run every distinct cut from the exact same rest history and queues."""
    times = sorted({t for t in schedule.values() if t is not None})
    if not times:
        return None, {}
    rig = Recorder(course.ground, Motor(**course.motor))
    original = rig.fork().simulate(raw["commands"])
    if (
        not np.array_equal(original.trace.pose, raw["poses"])
        or not np.array_equal(original.contact.peak, raw["peak"])
        or not np.array_equal(original.trace.twist[-10:], raw["end_twist"])
    ):
        raise ValueError("different unchanged drive")
    trials = {}
    for t in times:
        actions = request_copy(raw["commands"], t)
        replay = rig.fork().simulate(actions)
        check_prefix(original, replay, t // PERIOD_MS)
        changed = not np.array_equal(actions, raw["commands"])
        if not changed and original.key != replay.key:
            raise ValueError("unchanged demand changed solver trace")
        trials[t] = Trial(t, changed, replay, rig.model)
    return original, trials
