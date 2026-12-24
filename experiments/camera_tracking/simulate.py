"""Simulate one closed-loop run. Never pass plant state into the control law."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from contact_study.instrumented import Inspector
from corridor_study import choice, experiment
from feedback_study import simulate as departure
from progress_study import flights
from rover_dynamics.episodes import BLOCK, HISTORY
from rover_dynamics.run import Rig, Motor, Trace
from rover_replay.records import natural
from terrain_forecast.observer import NumPy
from trajectory_study import route, planner
from trajectory_study.simulate import TICKS, TILT_LIMIT, Event, Rollout
from visual_motion import (
    fusion as F,
    online as O,
    profile as P,
    render as R,
    scene as S,
)
from . import policy as Q

COUNT = route.MOVING // route.INTERVALS
SIZES = {
    "test": 192,
    "combined": 256,
    "changed": 128,
    "bands": 128,
    "soft": 128,
    "restored": 128,
}


@dataclass(frozen=True)
class Experiment:
    settings: choice.Settings
    controls: dict


def setup(native=False):
    backend = NumPy
    if native:
        from terrain_forecast.native import Native

        backend = Native()
    # Same survey constants as corridor_study.models.Suite, no motion,
    # contour or six-encoder model required to project one disparity image.
    cfg = choice.Settings(
        reserve=0.05, speed=0.915, levels=2, reward=9.0, check_first=True, native=native
    )
    return Experiment(cfg, {"rolling": planner.Predictors(backend=backend)})


@dataclass(frozen=True)
class Optics:
    exposure: R.Exposure
    seed: int
    lost: tuple[int, ...]


def course(seed, part, index):
    if part not in SIZES:
        raise ValueError("camera trial condition")
    natural(index, 0, SIZES[part] - 1)
    subset = part if part in ("test", "combined", "changed") else "combined"
    c = flights.course(seed, subset, index)
    style = part if part in ("bands", "soft") else "compound"
    scene = S.draw(seed, style, index)
    optical = replace(scene.optical, mount=c.camera)
    lost = tuple(int(i) for i in np.flatnonzero(np.repeat(c.outages, route.INTERVALS)))
    if part == "restored":
        lost = ()
    return c, Optics(optical, scene.texture, lost)


def noise(seed, index):
    rng = np.random.default_rng([seed, index, 764501])
    bias = rng.normal(0, 0.003, 3)
    stationary = bias + rng.normal(0, 0.007, (100, 3))
    measured = bias + rng.normal(0, 0.007, (TICKS + 1, 3)) - stationary.mean(0)
    return measured, rng.normal(0, 0.003, 3)


def world(origin, pose):
    c, s = np.cos(origin[2]), np.sin(origin[2])
    return origin + np.array(
        [c * pose.x - s * pose.y, s * pose.x + c * pose.y, pose.yaw]
    )


@dataclass(frozen=True)
class Recording:
    run: experiment.Run
    evidence: dict
    views: str


def scenario(seed, part, index, bank):
    c, opt = course(seed, part, index)
    start = departure.survey(c, bank, "simple", f"camera-{seed}-{index}")
    return c, opt, start, noise(seed, index)


def drive(c, opt, start, errors, method, net=None, *, timing=None):
    """Measurement creation and contact scoring are outside the policy."""
    if method not in Q.ARMS or (net is not None) != (method in Q.NEURAL):
        raise ValueError("controller identity")
    rig = Inspector(c.ground, Motor(**c.motor))
    for _ in range(HISTORY):
        state = Rig.tick(rig, 0.0, 0.0)
    if not np.array_equal(state.pose + c.poses[0], start.pose):
        raise ValueError("different preflight origin")

    noise_rate, noise_up = errors
    gyro = np.empty((TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + noise_rate[0]
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise_up
    camera = method in Q.OPTICAL and not start.proposal.held
    renderer = R.Renderer(opt.seed, opt.exposure) if camera else None
    views = []

    def frame(k):
        if renderer is None or k in opt.lost:
            return None
        pair = renderer.capture(rig, k)
        views.extend((pair.left, pair.right))
        return pair

    gate, mount = P.load()
    observer = O.Track("none", F.PRIMARY, mount, up, frame(0), gate)
    plan = start.proposal
    pose = start.pose.copy()
    held = 0 if plan.held else None
    reason = plan.reason
    previous = None
    states = [state]
    events = []
    commands = np.zeros((TICKS, 2))
    block = np.zeros((route.LENGTH, 2), "f4")
    motion = np.zeros((route.LENGTH, 3), "f4")
    images = np.zeros((route.LENGTH, 4, 14), "f4")
    quality = np.zeros((route.LENGTH, 8), "f4")
    fixes = np.zeros((COUNT, 3))
    scheduled = np.zeros((route.LENGTH, 2), "f4")
    proposed = []
    forecast = []
    for at in range(route.LENGTH):
        if held is None and at < route.MOVING and at % route.INTERVALS == 0:
            j = at // route.INTERVALS
            if method == "fix":
                pose = state.pose + c.poses[j]
            fixes[j] = pose
            if timing is not None:
                timing.start()
            target = plan.command.target(at, pose)
            action = Q.decision(method, target, block[:at], motion[:at], previous, net)
            if timing is not None:
                timing.stop("control")
            events.append(Event(at, pose.copy(), action, None))
            previous = action.requests
            scheduled[at : at + route.INTERVALS] = previous[: route.INTERVALS]
            proposed.append(previous)
            if action.predicted is not None:
                forecast.append(action.predicted)

        begin = at * BLOCK
        end = begin + BLOCK
        for tick in range(begin, end):
            if held is None:
                commands[tick] = scheduled[at]
            requested = commands[tick]
            if np.max(np.abs(requested)) > route.MAX_SPEED + 1e-6:
                raise ValueError("unbounded simulated request")
            state = rig.tick(*map(float, requested))
            states.append(state)
            gyro[tick + 1] = rig.data.qvel[3:6] + noise_rate[tick + 1]
            if held is None and (state.belly or state.tilt > TILT_LIMIT):
                held = tick + 1
                reason = "contact" if state.belly else "tilt"
        pair = frame(at + 1)
        if timing is not None:
            timing.start()
        reading = observer.update(
            at + 1, commands[begin:end], None, gyro[begin : end + 1], pair
        )
        if timing is not None:
            timing.stop("camera" if pair is not None and at not in opt.lost else "gap")
        pose = world(start.pose, reading.motion.pose)
        block[at] = reading.summary[:2]
        motion[at] = (*reading.motion.velocity, reading.motion.yaw_rate)
        images[at] = reading.optical.solutions
        quality[at] = reading.optical.quality

    trace = Trace.stack(commands, states)
    target = c.route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    actual = Rollout(trace, events, held, reason, target)
    impact = rig.contacts()
    run = experiment.Run(
        plan,
        actual,
        experiment.desired(plan.command, target),
        impact,
        impact.summary(rig.model),
        start.image,
        start.pose,
    )
    record = dict(
        up=up,
        gyro=gyro,
        images=images,
        quality=quality,
        motion=motion,
        feedback=fixes,
        offers=np.frombuffer(bytes.fromhex(S.identify(proposed)), dtype="u1"),
        predictions=np.frombuffer(bytes.fromhex(S.identify(forecast)), dtype="u1"),
    )
    return Recording(run, record, S.identify(views))
