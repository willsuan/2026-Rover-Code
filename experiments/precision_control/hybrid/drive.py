"""Isolated 20 ms physics harness. Keep the original departure and vetoes fixed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from camera_tracking import policy
from precision_motion import glare
from rover_replay.geometry import Pose
from trajectory_study import route

from .. import simulate
from ..simulate import CLOCK, S, stamp
from . import sensor

ARMS = tuple(sensor.METHODS)
PARTS = dict(
    combined=256,
    repeat=256,
    ordinary=96,
    restored=96,
    braking=96,
    brief=64,
    stale=64,
    bands=48,
    soft=48,
    glare=48,
    blind=48,
    changed=48,
    raised=16,
    lowered=16,
    pitch=16,
)
TIMING = ("braking", "brief", "stale")


def original(part):
    if part not in PARTS:
        raise ValueError("unknown loss condition")
    return "combined" if part == "repeat" or part in TIMING else part


def outage(part, index, nominal):
    """Only this fixture knows the interruption schedule."""
    if part == "braking":
        return tuple(range(58, 66))
    if part == "stale":
        return tuple(range(nominal[0], nominal[0] + 14))
    if part == "brief":
        start = nominal[0] + (index // 7) % 2
        return tuple(range(start, start + 1 + index % 7))
    return tuple(nominal)


def scenario(seed, part, index, bank):
    c, opt, start, noise = simulate.scenario(seed, original(part), index, bank)
    return c, replace(opt, lost=outage(part, index, opt.lost)), start, noise


def blank():
    return dict(
        native=np.zeros((route.LENGTH, 3), "f4"),
        forecast=np.zeros(route.LENGTH, bool),
        status=np.full(route.LENGTH, ord("."), "u1"),
        measured=np.zeros((route.LENGTH, 2)),
        applied=np.zeros((route.LENGTH, 2)),
    )


def drive(c, opt, start, errors, part, arm):
    if arm not in ARMS or part not in PARTS:
        raise ValueError("unregistered control")
    rig = S.Inspector(c.ground, S.Motor(**c.motor))
    for _ in range(S.HISTORY):
        state = S.Rig.tick(rig, 0.0, 0.0)
    if not np.array_equal(state.pose + c.poses[0], start.pose):
        raise ValueError("different preflight pose")

    plan = start.proposal
    noise_rate, noise_up = errors
    gyro = np.empty((S.TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + noise_rate[0]
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise_up
    has_eye = not plan.held and part != "blind"
    renderer = S.R.Renderer(opt.seed, opt.exposure) if has_eye else None
    received = np.zeros(CLOCK, bool)
    pixels = np.zeros((CLOCK, 32), "u1")
    views = []

    def frame(index):
        if renderer is None or index in opt.lost:
            return None
        pair = renderer.capture(rig, index)
        if part == "glare" and index <= S.S.COUNT:
            pair = glare.saturate(pair, index)
        received[index] = True
        pixels[index] = stamp((pair.left, pair.right))
        views.extend((pair.left, pair.right))
        return pair

    observer = None if plan.held else sensor.Track(arm, up, frame(0))
    estimate = np.tile(start.pose, (CLOCK, 1))
    held = 0 if plan.held else None
    reason = plan.reason
    previous = None
    states = [state]
    events = []
    commands = np.zeros((S.TICKS, 2))
    block = np.zeros((route.LENGTH, 2), "f4")
    motion = np.zeros((route.LENGTH, 3), "f4")
    supported = np.zeros(route.LENGTH, bool)
    scheduled = np.zeros_like(block)
    proposed = []
    forecast = []
    extra = blank()
    for at in range(route.LENGTH):
        if held is None and at < route.MOVING and at % route.INTERVALS == 0:
            pose = estimate[at].copy()
            target = plan.command.target(at, pose)
            action = policy.decision(
                "identified", target, block[:at], motion[:at], previous
            )
            events.append(S.Event(at, pose, action, None))
            previous = action.requests
            scheduled[at : at + route.INTERVALS] = previous[: route.INTERVALS]
            proposed.append(previous)
            forecast.append(action.predicted)
        begin = at * S.BLOCK
        end = begin + S.BLOCK
        for tick in range(begin, end):
            if held is None:
                commands[tick] = scheduled[at]
            requested = commands[tick]
            if np.max(np.abs(requested)) > route.MAX_SPEED + 1e-6:
                raise ValueError("unbounded simulated request")
            state = rig.tick(*map(float, requested))
            states.append(state)
            gyro[tick + 1] = rig.data.qvel[3:6] + noise_rate[tick + 1]
            # Independent inhibition only. It never supplies a pose or velocity.
            if held is None and (state.belly or state.tilt > S.TILT_LIMIT):
                held = tick + 1
                reason = "contact" if state.belly else "tilt"

        if observer is not None:
            reading = observer.update(
                at + 1,
                commands[begin:end],
                gyro[begin : end + 1],
                frame(at + 1),
                held is None and at + 1 <= route.MOVING - route.INTERVALS,
            )
            estimate[at + 1] = S.world(start.pose, Pose(*map(float, reading.pose)))
            block[at] = commands[begin:end].mean(0)
            motion[at] = reading.speed
            supported[at] = reading.supported
            extra["status"][at] = ord(reading.code)
            for name in ("native", "forecast", "measured", "applied"):
                extra[name][at] = getattr(reading, name)

    trace = S.Trace.stack(commands, states)
    target = c.route.sample(np.arange(S.TICKS + 1) / S.BLOCK)[0]
    actual = S.Rollout(trace, events, held, reason, target)
    impact = rig.contacts()
    run = S.experiment.Run(
        plan,
        actual,
        S.experiment.desired(plan.command, target),
        impact,
        impact.summary(rig.model),
        start.image,
        start.pose,
    )
    record = dict(
        up=up,
        gyro=gyro,
        motion=motion,
        estimate=estimate,
        received=received,
        supported=supported,
        pixels=pixels,
        offers=stamp(proposed),
        predictions=stamp(forecast),
        **extra,
    )
    return S.Recording(run, record, S.S.identify(views))
