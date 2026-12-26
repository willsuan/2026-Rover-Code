"""Closed-loop follow-up with newly completed velocity pairs and unchanged pose."""

from __future__ import annotations

import numpy as np

from camera_tracking import policy
from precision_motion import glare, online
from rover_replay.geometry import Pose
from trajectory_study import route

from .. import reader, simulate
from ..simulate import S, CLOCK
from . import correction as V

ARMS = (*V.METHODS, "precision", "targeted_native", "incumbent")
PARTS = dict(
    combined=192,
    repeat=192,
    ordinary=96,
    restored=32,
    bands=32,
    soft=32,
    glare=64,
    blind=32,
    changed=32,
    raised=16,
    lowered=16,
    pitch=16,
)


def blank():
    return dict(
        prior=np.zeros((route.LENGTH, 3), "f4"),
        edge=np.zeros((V.WINDOWS, V.WIDTH)),
        delta=np.zeros((V.WINDOWS, 2)),
        status=np.zeros(V.WINDOWS, "u1"),
        age=np.full(V.WINDOWS + 1, -1, "i1"),
    )


def drive(c, opt, start, noise, part, arm):
    if arm not in ARMS or part not in PARTS:
        raise ValueError("unregistered velocity condition")
    if arm not in V.METHODS:
        baseline = simulate.drive(
            c, opt, start, noise, "combined" if part == "repeat" else part, arm
        )
        return S.Recording(baseline.run, baseline.evidence | blank(), baseline.views)
    return corrected(c, opt, start, noise, part, arm)


def corrected(c, opt, start, noise, part, method):
    """Only fitted body velocities change. All physical records stay in this harness."""
    plan = start.proposal
    rig = S.Inspector(c.ground, S.Motor(**c.motor))
    for _ in range(S.HISTORY):
        state = S.Rig.tick(rig, 0.0, 0.0)
    if not np.array_equal(state.pose + c.poses[0], start.pose):
        raise ValueError("changed preflight")
    errors, noise_up = noise
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise_up
    gyro = np.zeros((S.TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + errors[0]
    photos = np.zeros((CLOCK, 32), "u1")
    received = np.zeros(CLOCK, bool)
    views = []
    renderer = (
        None if plan.held or part == "blind" else S.R.Renderer(opt.seed, opt.exposure)
    )

    def frame(i):
        if renderer is None or i % 2 or i in opt.lost:
            return None
        pair = renderer.capture(rig, i)
        if part == "glare" and i <= S.S.COUNT:
            pair = glare.saturate(pair, i)
        received[i] = True
        photos[i] = simulate.stamp((pair.left, pair.right))
        views.extend((pair.left, pair.right))
        return pair

    observer = None if plan.held else online.Tracker(reader.models()[0], up, frame(0))
    held = 0 if plan.held else None
    reason = plan.reason
    states = [state]
    events = []
    offers = []
    forecasts = []
    commands = np.zeros((S.TICKS, 2))
    pending = np.zeros((route.LENGTH, 2), "f4")
    history = np.zeros_like(pending)
    estimate = np.tile(start.pose, (CLOCK, 1))
    signals = blank()
    signals["status"][:] = ord("D" if plan.held else "H")
    motion = np.zeros_like(signals["prior"])
    supported = np.zeros(route.LENGTH, bool)
    for at in range(route.LENGTH):
        if at < route.MOVING and at % 2 == 0 and held is None:
            pose = estimate[at].copy()
            action = policy.decision(
                "identified",
                plan.command.target(at, pose),
                history[:at],
                motion[:at],
                offers[-1] if offers else None,
            )
            events.append(S.Event(at, pose, action, None))
            offers.append(action.requests)
            forecasts.append(action.predicted)
            pending[at : at + 2] = action.requests[:2]
        begin = at * S.BLOCK
        end = begin + S.BLOCK
        for tick in range(begin, end):
            if held is None:
                commands[tick] = pending[at]
            if np.max(abs(commands[tick])) > route.MAX_SPEED + 1e-6:
                raise ValueError("unbounded simulated request")
            state = rig.tick(*map(float, commands[tick]))
            states.append(state)
            gyro[tick + 1] = rig.data.qvel[3:6] + errors[tick + 1]
            if held is None and (state.belly or state.tilt > S.TILT_LIMIT):
                held = tick + 1
                reason = "contact" if state.belly else "tilt"
        if observer is not None:
            reading, obs, detail = observer.update(
                at + 1, commands[begin:end], gyro[begin : end + 1], frame(at + 1)
            )
            history[at] = commands[begin:end].mean(0)
            # Fields 2 to 4 already contain the no-encoder prior and observed gyro.
            signals["prior"][at] = obs.body[2:5]
            motion[at] = signals["prior"][at]
            estimate[at + 1] = S.world(start.pose, Pose(*map(float, reading.pose)))
            supported[at] = reading.reason == "updated"

            # No earlier plan could consume either sample of this pair.
            i = at + 1
            if i % 2 == 0 and i <= V.LAST_INDEX and held is None:
                j = i // 2 - 1
                signals["edge"][j] = V.observe(reading, obs, detail)
                code, residual = V.choose(method, i, signals["edge"][j])
                signals["status"][j] = ord(code)
                signals["delta"][j] = residual
                headings = estimate[i - 2 : i + 1, 2] - estimate[0, 2]
                motion[i - 2 : i] = V.distribute(
                    signals["prior"][i - 2 : i], headings, residual
                )

    signals["age"] = V.recency(signals["status"].tobytes().decode("ascii"))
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
    evidence = dict(
        up=up,
        gyro=gyro,
        motion=motion,
        estimate=estimate,
        received=received,
        supported=supported,
        pixels=photos,
        offers=simulate.stamp(offers),
        predictions=simulate.stamp(forecasts),
        **signals,
    )
    return S.Recording(run, evidence, S.S.identify(views))
