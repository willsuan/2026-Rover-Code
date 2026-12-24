"""Run one controller against an isolated simulator with causal sensor feedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_dynamics.episodes import BLOCK, HISTORY
from rover_dynamics.run import Motor, Rig, Trace
from rover_dynamics.observations import History
from rover_dynamics.scores import wrapped
from terrain_forecast.sensor import SHAPE, capture

from .route import MOVING, INTERVALS, LENGTH, MAX_SPEED, Observation, Gains
from .planner import POLICIES, VISUAL, Search, Choice, select

TILT_LIMIT = 0.35
TICKS = LENGTH * BLOCK


@dataclass(frozen=True)
class Event:
    at: int
    measured: np.ndarray
    decision: Choice
    frame: np.ndarray | None


@dataclass(frozen=True)
class Rollout:
    trace: Trace
    events: list[Event]
    held_at: int | None
    reason: str
    target: np.ndarray

    def metrics(self):
        trace = self.trace
        delta = trace.pose[1:] - self.target[1:]
        pos = np.linalg.norm(delta[:, :2], axis=1)
        yaw = abs(wrapped(delta[:, 2]))
        commands = trace.commands[::BLOCK]
        diffs = np.diff(commands, axis=0, prepend=np.zeros((1, 2)))
        end_speed = np.linalg.norm(trace.twist[-10:, :2], axis=1).max()
        end_turn = abs(trace.twist[-10:, 2]).max()
        stable = end_speed <= 0.025 and end_turn <= 0.04
        success = (
            self.held_at is None and stable and pos[-1] <= 0.08 and yaw[-1] <= 0.08
        )
        return dict(
            mean_m=float(pos.mean()),
            rmse_m=float(np.sqrt(np.mean(pos**2))),
            worst_m=float(pos.max()),
            end_m=float(pos[-1]),
            mean_yaw_rad=float(yaw.mean()),
            end_yaw_rad=float(yaw[-1]),
            peak_tilt_rad=float(trace.tilt.max()),
            variation_mps=float(abs(diffs).sum() / 2),
            peak_request_mps=float(abs(commands).max()),
            peak_delta_mps=float(abs(diffs).max()),
            low_load_fraction=float((trace.normal.min(1) < 1).mean()),
            body_contact=bool(trace.belly.any()),
            held=self.held_at is not None,
            end_speed_mps=float(end_speed),
            end_turn_radps=float(end_turn),
            settled=bool(stable),
            success=bool(success),
            missing_frames=sum(bool(e.decision.missing) for e in self.events),
            decisions=len(self.events),
        )


def history(requests, outputs, at):
    start = at
    # Slots 0:20 contain the two-second stationary prefix at reset.
    segment = slice(start, start + 20)
    return History(
        requests[segment][None].copy(),
        outputs[segment, :6][None].copy(),
        outputs[segment, 6][None].copy(),
    )


def evaluate(course, name, bank, *, gains=Gains(), search=Search(), retain=False):
    if name not in POLICIES:
        raise ValueError("unknown study arm")
    rig = Rig(course.ground, Motor(**course.motor))
    commands = np.zeros((LENGTH + 20, 2), np.float32)
    outputs = np.empty((LENGTH + 20, 7), np.float32)

    def sense(slot, state):
        outputs[slot] = np.append(state.rates, state.twist[2]) + course.sensors[slot]

    for k in range(HISTORY):
        state = rig.tick(0.0, 0.0)
        if (k + 1) % BLOCK == 0:
            sense(k // BLOCK, state)
    poses = [state]
    moves = []
    events = []
    previous = None
    held_at = None
    reason = ""
    for at in range(LENGTH):
        if held_at is None and at < MOVING and at % INTERVALS == 0:
            i = at // INTERVALS
            measured = state.pose + course.poses[i]
            frame = None
            if name in VISUAL:
                frame = (
                    np.zeros(SHAPE, np.uint16)
                    if course.outages[i]
                    else capture(rig, int(course.images[i]), course.camera)
                )
            query = Observation(
                history(commands, outputs, at), course.route.target(at, measured), frame
            )
            decision = select(
                name,
                query,
                bank,
                int(course.proposals[i]),
                previous=previous,
                gains=gains,
                search=search,
            )
            events.append(Event(at, measured, decision, frame if retain else None))
            previous = decision.requests
            commands[20 + at : 20 + at + INTERVALS] = decision.requests[:INTERVALS]
        for j in range(BLOCK):
            # This latch belongs to the independent simulator harness. It
            # observes physical failures after stepping. It is not a planner
            # input or a device safety circuit.
            left, right = commands[20 + at] if held_at is None else (0.0, 0.0)
            if max(abs(left), abs(right)) > MAX_SPEED + 1e-6:
                raise ValueError("study request limit")
            state = rig.tick(float(left), float(right))
            poses.append(state)
            moves.append((left, right))
            if held_at is None and (state.belly or state.tilt > TILT_LIMIT):
                held_at = at * BLOCK + j + 1
                reason = "contact" if state.belly else "tilt"
        sense(at + 20, state)
    target = course.route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    return Rollout(Trace.stack(moves, poses), events, held_at, reason, target)
