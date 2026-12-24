"""Apply the estimate for real in a separate synthetic six-wheel plant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from contact_study.instrumented import Inspector
from corridor_study import experiment, choice, preflight
from hazard_map import world
from rover_dynamics.run import Rig, Motor, Trace
from rover_dynamics.episodes import BLOCK, HISTORY
from terrain_forecast import sensor
from trajectory_study import planner, trials
from trajectory_study.route import (
    LENGTH,
    INTERVALS,
    MOVING,
    MAX_SPEED,
    Observation,
    reference_plan,
)
from trajectory_study.simulate import TICKS, TILT_LIMIT, history, Event, Rollout
from wheel_localization import signals as S

from . import observer as O

FAMILIES = ("rolling", "simple")


@dataclass(frozen=True)
class Start:
    proposal: choice.Proposal
    image: np.ndarray
    pose: np.ndarray


def survey(c, bank, family, session):
    """Parked camera only. No later render or simulated trajectory."""
    if family not in FAMILIES:
        raise ValueError("survey family")
    rig = Rig(c.ground, Motor(**c.motor))
    burst = family == "rolling"
    record = preflight.Recorder(session) if burst else None
    key = int(c.images[0])
    if burst:
        extra = (
            np.random.default_rng([key, 2710]).normal(size=(world.FRAMES, 7))
            * S.RATE_STD
        )
    for k in range(HISTORY):
        state = rig.tick(0.0, 0.0)
        slot = HISTORY - 1 - k
        if burst and 0 < slot < world.FRAMES:
            image = (
                np.zeros(sensor.SHAPE, np.uint16)
                if c.outages[0]
                else sensor.disparity(
                    sensor.ideal(rig, c.camera), world.generator(key, slot), c.camera
                )
            )
            record.capture(
                k + 1, image, np.append(state.rates, state.twist[2]) + extra[slot]
            )
    first = state.pose + c.poses[0]
    initial = (
        np.zeros(sensor.SHAPE, np.uint16)
        if c.outages[0]
        else sensor.capture(rig, key, c.camera)
    )
    contour = None
    if burst:
        m = (np.append(state.rates, state.twist[2]) + c.sensors[19]).astype(np.float32)
        record.capture(HISTORY, initial, m)
        result = record.finish(bank.maps["learned"], HISTORY)
        grid, contour = result.preview, result.contour
    else:
        grid = bank.controls["rolling"].backend.project(initial)
    plan = choice.resolve(
        "detour", c.route, first, grid, bank.settings, contour=contour
    )
    return Start(plan, initial, first)


def simple(target):
    """No action predictor and no hidden encoder input."""
    return planner.Choice(reference_plan(target, trials.GAINS), None, None, None, "", 1)


@dataclass(frozen=True)
class Trial:
    run: experiment.Run
    evidence: np.ndarray
    decisions: np.ndarray


def evaluate(c, departure, family, name, bank, session, draws):
    """Feedback changes actions. The simulated evaluator alone sees all state."""
    if family not in FAMILIES or name not in O.ARMS:
        raise ValueError("tracking configuration")
    control = family == "rolling"
    cfg = O.ARMS[name]
    zero, errors = draws
    if errors.shape != (TICKS + 1, 7):
        raise ValueError("acquisition timing")
    rig = Inspector(c.ground, Motor(**c.motor))
    u = np.zeros((LENGTH + 20, 2), np.float32)
    y = np.empty((LENGTH + 20, 7), np.float32) if control else None

    def sample(slot):
        if control:
            y[slot] = np.append(state.rates, state.twist[2]) + c.sensors[slot]

    for k in range(HISTORY):
        state = Rig.tick(rig, 0.0, 0.0)
        if (k + 1) % BLOCK == 0:
            sample(k // BLOCK)
    first = departure.pose
    if not np.array_equal(state.pose + c.poses[0], first):
        raise ValueError("different survey origin")

    def acquire(t):
        return np.append(state.rates, state.twist[2]) + errors[t]

    pose = first.copy()
    if cfg is not None:
        columns = O.selected(cfg)
        receiver = O.Receiver(session, cfg, first, zero[:, columns])
        receiver.submit((0.0, 0.0), acquire(0)[columns])

    previous = None
    plan = departure.proposal
    held = 0 if plan.held else None
    reason = plan.reason
    states = [state]
    commands = []
    events = []
    observations = np.zeros((MOVING // INTERVALS, 3))
    for at in range(LENGTH):
        if held is None and at < MOVING and at % INTERVALS == 0:
            i = at // INTERVALS
            # Privileged comparator is the only consumer of later positions.
            if cfg is None:
                pose = state.pose + c.poses[i]
            observations[i] = pose
            target = plan.command.target(at, pose)
            if control:
                query = Observation(history(u, y, at), target, None)
                d = planner.select(
                    "adaptive",
                    query,
                    bank.controls["rolling"],
                    int(c.proposals[i]),
                    previous=previous,
                    gains=trials.GAINS,
                    search=trials.SEARCH,
                )
            else:
                d = simple(target)
            events.append(Event(at, pose.copy(), d, None))
            previous = d.requests
            u[20 + at : 20 + at + INTERVALS] = d.requests[:INTERVALS]
        for j in range(BLOCK):
            tick = at * BLOCK + j + 1
            left, right = u[20 + at] if held is None else (0.0, 0.0)
            if max(abs(left), abs(right)) > MAX_SPEED + 1.0e-6:
                raise ValueError("excessive synthetic request")
            state = rig.tick(float(left), float(right))
            commands.append((left, right))
            states.append(state)
            if cfg is not None:
                result = receiver.submit(commands[-1], acquire(tick)[columns])
                if j == BLOCK - 1:
                    if result is None:
                        raise ValueError("incomplete pose update")
                    pose = result
            if held is None and (state.belly or state.tilt > TILT_LIMIT):
                held = tick
                reason = "contact" if state.belly else "tilt"
        sample(at + 20)
    trace = Trace.stack(commands, states)
    target = c.route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    physical = Rollout(trace, events, held, reason, target)
    impact = rig.contacts()
    run = experiment.Run(
        plan,
        physical,
        experiment.desired(plan.command, target),
        impact,
        impact.summary(rig.model),
        departure.image,
        first,
    )
    # Reconstruct the observation log separately, including withheld channels
    # for auditing the wiring. The controller cannot access this matrix.
    raw = np.column_stack((trace.rates, trace.twist[:, 2])) + errors - zero.mean(0)
    evidence = S.reduce(trace.commands[None], raw[None])[0]
    return Trial(run, evidence, observations)
