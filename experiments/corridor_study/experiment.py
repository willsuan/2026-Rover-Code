"""Compare approved reference alternatives in a disconnected simulator."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from contact_study.instrumented import Inspector, Impact
from rover_dynamics.episodes import BLOCK, HISTORY
from rover_dynamics.run import Rig, Motor, Trace
from terrain_forecast import sensor
from trajectory_study.route import INTERVALS, MOVING, LENGTH, MAX_SPEED, Observation
from trajectory_study.simulate import Event, Rollout, history, TICKS, TILT_LIMIT
from trajectory_study import planner, trials

from . import choice, preflight


@dataclass(frozen=True)
class Run:
    proposal: choice.Proposal
    physical: Rollout
    intended: np.ndarray
    contact: Impact
    contact_summary: dict
    initial_image: np.ndarray
    measured: np.ndarray
    survey: preflight.Map | None = None

    def summary(self):
        trace = self.physical.trace
        status = self.physical.metrics()
        p = self.proposal
        steps = np.diff(trace.pose[:, :2], axis=0)
        path_error = np.linalg.norm(trace.pose[1:, :2] - self.intended[1:, :2], axis=1)
        return dict(
            original=status,
            no_contact_success=(
                status["success"]
                and not p.held
                and self.contact_summary["first_ms"] is None
            ),
            first_hold=self.physical.held_at,
            hold_reason=p.reason or self.physical.reason,
            declined=p.held,
            rerouted=p.changed,
            clearance_m=p.chosen_gap,
            nominal_m=p.original_gap,
            eligible=p.eligible,
            candidates=p.candidates,
            coverage=p.support,
            demand_m=p.demand,
            knots_m=list(p.knots) if p.knots is not None else None,
            raised_cells=p.raised,
            impact=self.contact_summary,
            travel_m=float(np.hypot(*steps.T).sum()),
            tracking_m=float(path_error.mean()),
            end_m=status["end_m"],
            end_yaw_rad=status["end_yaw_rad"],
        )


def desired(command, requested):
    if command is None:
        return np.repeat(requested[:1], len(requested), axis=0)
    if isinstance(command, choice.Route):
        return requested.copy()
    time = np.arange(TICKS + 1) / BLOCK
    return np.column_stack(
        [np.interp(time, np.arange(MOVING + 1), x) for x in command.poses.T]
    )


def attempt(
    course,
    policy,
    bank,
    *,
    cfg=choice.Settings(),
    controller="height",
    retain=False,
    mapper=None,
    session="fixture",
    region=None,
):
    """The pre-departure planner cannot see the simulator or true trajectory."""
    if controller not in (*planner.VISUAL, "adaptive"):
        raise ValueError("unsupported trial controller")
    if (region is not None) != (policy == "region") or (
        region is not None and mapper is None
    ):
        raise ValueError("region planner requires a distinct study and survey")
    if mapper is not None and policy not in ("detour", "veto", "region"):
        raise ValueError("survey requires a terrain-aware policy")
    recorder = preflight.Recorder(session) if mapper is not None else None
    rig = Inspector(course.ground, Motor(**course.motor))
    commands = np.zeros((LENGTH + 20, 2), np.float32)
    signals = np.empty((LENGTH + 20, 7), np.float32)

    def sense(slot, state):
        signals[slot] = np.append(state.rates, state.twist[2]) + course.sensors[slot]

    if recorder is not None:
        from hazard_map import world

        key = int(course.images[0])
        extra = np.random.default_rng([key, 2710]).normal(size=(world.FRAMES, 7)) * (
            [0.04] * 6 + [0.01]
        )
    for k in range(HISTORY):
        state = Rig.tick(rig, 0.0, 0.0)
        if (k + 1) % BLOCK == 0:
            sense(k // BLOCK, state)
        slot = HISTORY - 1 - k
        if recorder is not None and 0 < slot < world.FRAMES:
            frame = (
                np.zeros(sensor.SHAPE, np.uint16)
                if course.outages[0]
                else sensor.disparity(
                    sensor.ideal(rig, course.camera),
                    world.generator(key, slot),
                    course.camera,
                )
            )
            feedback = np.append(state.rates, state.twist[2]) + extra[slot]
            recorder.capture(k + 1, frame, feedback)

    def image(i):
        if course.outages[i]:
            return np.zeros(sensor.SHAPE, np.uint16)
        return sensor.capture(rig, int(course.images[i]), course.camera)

    first = state.pose + course.poses[0]
    initial = image(0)
    mapping = None
    if recorder is None:
        preview = bank.backend.project(initial)
        contour = None
    else:
        recorder.capture(HISTORY, initial, signals[19])
        mapping = recorder.finish(mapper, HISTORY)
        preview, contour = mapping.preview, mapping.contour
    if region is None:
        proposal = choice.resolve(
            policy, course.route, first, preview, cfg, contour=contour
        )
    else:
        proposal = region(course.route, first.copy(), mapping, cfg)
        if not isinstance(proposal, choice.Proposal) or (
            preview.reason and not proposal.held
        ):
            raise ValueError("invalid region proposal or missing stereo evidence")
    target = course.route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    desired_path = desired(proposal.command, target)
    states = [state]
    moves = []
    events = []
    held_at = 0 if proposal.held else None
    reason = proposal.reason
    previous = None
    for at in range(LENGTH):
        if held_at is None and at < MOVING and at % INTERVALS == 0:
            i = at // INTERVALS
            measured = state.pose + course.poses[i]
            frame = (
                (initial if not i else image(i))
                if controller in planner.VISUAL
                else None
            )
            query = Observation(
                history(commands, signals, at),
                proposal.command.target(at, measured),
                frame,
            )
            d = planner.select(
                controller,
                query,
                bank,
                int(course.proposals[i]),
                previous=previous,
                gains=trials.GAINS,
                search=trials.SEARCH,
            )
            events.append(Event(at, measured, d, frame if retain else None))
            previous = d.requests
            commands[20 + at : 20 + at + INTERVALS] = d.requests[:INTERVALS]
        for j in range(BLOCK):
            left, right = commands[20 + at] if held_at is None else (0.0, 0.0)
            if max(abs(left), abs(right)) > MAX_SPEED + 1e-6:
                raise ValueError("reference trial wheel request")
            state = rig.tick(float(left), float(right))
            states.append(state)
            moves.append((left, right))
            if held_at is None and (state.belly or state.tilt > TILT_LIMIT):
                held_at = at * BLOCK + j + 1
                reason = "contact" if state.belly else "tilt"
        sense(at + 20, state)
    physical = Rollout(Trace.stack(moves, states), events, held_at, reason, target)
    contact = rig.contacts()
    return Run(
        proposal,
        physical,
        desired_path,
        contact,
        contact.summary(rig.model),
        initial,
        first,
        mapping,
    )
