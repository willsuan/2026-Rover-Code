"""Run a single paired policy in the disconnected camera tracking fixture."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from camera_tracking import policy, simulate as S
from precision_motion import glare
from rover_replay.geometry import Pose
from trajectory_study import route

from . import reader

PARTS = dict(
    combined=256,
    ordinary=128,
    restored=64,
    bands=64,
    soft=64,
    glare=64,
    blind=64,
    changed=64,
    raised=32,
    lowered=32,
    pitch=32,
)
MOUNT = {
    "raised": ("vertical_m", 0.05),
    "lowered": ("vertical_m", -0.035),
    "pitch": ("pitch", 0.04),
}
CLOCK = route.LENGTH + 1


def scenario(seed, part, index, bank):
    if part not in PARTS:
        raise ValueError("unknown precision panel")
    base = "test" if part == "ordinary" else part if part in S.SIZES else "combined"
    course, opt, start, noise = S.scenario(seed, base, index, bank)
    if part in MOUNT:
        # The departure survey remains identical. Perturb the moving camera only.
        field, shift = MOUNT[part]
        mount = opt.exposure.mount
        adjusted = replace(mount, **{field: getattr(mount, field) + shift})
        opt = replace(opt, exposure=replace(opt.exposure, mount=adjusted))
    if part == "blind":
        opt = replace(opt, lost=tuple(range(CLOCK)))
    return course, opt, start, noise


def stamp(values):
    return np.frombuffer(bytes.fromhex(S.S.identify(values)), dtype="u1")


def drive(c, opt, start, errors, part, arm):
    if arm not in reader.ARMS or part not in PARTS:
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
    has_eye = not plan.held and arm != "local" and part != "blind"
    renderer = S.R.Renderer(opt.seed, opt.exposure) if has_eye else None
    received = np.zeros(CLOCK, bool)
    pixels = np.zeros((CLOCK, 32), "u1")
    views = []

    def frame(index):
        if renderer is None or not reader.scheduled(arm, index) or index in opt.lost:
            return None
        pair = renderer.capture(rig, index)
        if part == "glare" and index <= S.S.COUNT:
            pair = glare.saturate(pair, index)
        received[index] = True
        pixels[index] = stamp((pair.left, pair.right))
        views.extend((pair.left, pair.right))
        return pair

    observer = None if plan.held else reader.Observer(arm, up, frame(0))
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
                at + 1, commands[begin:end], gyro[begin : end + 1], frame(at + 1)
            )
            estimate[at + 1] = S.world(start.pose, Pose(*map(float, reading.pose)))
            block[at] = commands[begin:end].mean(0)
            motion[at] = reading.speed
            supported[at] = reading.used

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
    )
    return S.Recording(run, record, S.S.identify(views))
