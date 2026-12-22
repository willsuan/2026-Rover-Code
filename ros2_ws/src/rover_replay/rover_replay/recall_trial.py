"""Truth-separated evaluation of stopping and retracing an explored route."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from .clock import Stamp
from .drive import Geometry, Plant, Response
from .executive import Phase
from .navigation import fixture_graph
from .path_score import distance as path_distance
from .records import Journal, Profile, Run, digest, finite, natural
from .recall import Order, RecallPolicy, RecallChassis
from .route_trial import Result, Sensors, hidden_obstacles, independent_gap, scene

FAULTS = (
    "none",
    "missing",
    "early",
    "old",
    "different",
    "writer",
    "stop",
    "stop_wait",
    "blind",
    "blocked",
    "no_fix",
    "host",
    "repeated",
    "cancel",
    "witness",
    "tf",
    "airborne",
)


def endpoint(history, metres):
    """Oracle uses truth samples, independent of estimated segment lengths."""
    if metres is None:
        return history[0]
    for i in range(len(history) - 1, 0, -1):
        a, b = history[i], history[i - 1]
        step = math.dist(a, b)
        if step >= metres:
            return tuple(x + (y - x) * metres / step for x, y in zip(a, b))
        metres -= step
    return None


def run_recall(
    seed=211,
    *,
    layout="none",
    at_ms=14000,
    metres=None,
    fault="none",
    capture=None,
    profile=None,
):
    if fault not in FAULTS or (
        metres is not None and (not finite(metres) or not 0.40 <= metres <= 100)
    ):
        raise ValueError("recall_case")
    profile = profile or Profile.read()
    if natural(at_ms, 1000, 85000) % profile.period_ms:
        raise ValueError("request_time")
    s = scene(seed)
    s = replace(s, obstacles=s.obstacles + hidden_obstacles(s, layout))
    distance = "full" if metres is None else f"{metres:.3f}"
    run = Run(
        f"recall-{seed}-{layout}-{at_ms}-{distance}-{fault}",
        1,
        seed,
        "local-review",
        profile.sha256,
    )
    j = Journal(run)
    policy = RecallPolicy(
        profile, j, s.terrain, fixture_graph(), s.initial, s.task, mapping=True
    )
    sensors = Sensors(s, "none")
    plant = Plant(
        s.start,
        Geometry(0.139, 0.141, 0.965),
        Response(1, 0.11, 0.99),
        Response(2, 0.13, 1.01),
    )
    chassis = RecallChassis(policy)
    if capture is not None:
        capture.begin(run, s.initial, s.terrain, s.task, 1.0, mapping=True, recall=True)
    order = Order(
        "recall", run.run_id, policy.task_id, 1, Stamp(1, at_ms - 20, 1), 57, metres
    )
    trace = []
    history = []
    min_margin = math.inf
    worst = 0.0
    inbound = []
    reference = None
    witness = None
    leg = None
    station = 0.0
    distance = None
    at_rest = False
    first_return = sent = trigger = terminal = last_hold = None
    prohibited = attempted = 0
    green = False
    for ms in range(0, s.task.deadline_ms + 3001, profile.period_ms):
        phase = policy.phase
        data = sensors.read(ms, plant, phase if not policy.follower else "retrace")
        pulse = None
        suspended = False
        if ms == at_ms:
            pulse = order
        if fault == "early" and ms == at_ms + 20:
            pulse = replace(order, action="confirm", stamp=Stamp(1, ms, 0))
            trigger = ms
        if (
            policy.rest_ms is not None
            and ms == policy.rest_ms + 80
            and not policy.denied
        ):
            if fault == "missing":
                trigger = ms
            else:
                pulse = replace(order, action="confirm", stamp=Stamp(1, ms - 20, 1))
                sent = ms
                if fault == "old":
                    pulse = replace(pulse, stamp=Stamp(1, policy.rest_ms, 1))
                    trigger = ms
                if fault == "different":
                    pulse = replace(pulse, request=order.request + 1)
                    trigger = ms
        if fault == "stop_wait" and ms == at_ms + 100:
            trigger = ms
            data = replace(data, external_stop=True)
        if policy.follower is not None and fault not in (
            "none",
            "missing",
            "early",
            "old",
            "different",
            "stop_wait",
        ):
            ready = (
                phase == "settle" if fault == "witness" else policy.follower.arc >= 0.60
            )
            if trigger is None and ready:
                trigger = ms
            if trigger is not None:
                if fault == "blocked":
                    rays = data.scan.metres.copy()
                    rays[:4] = 0.84
                    data = replace(data, scan=replace(data.scan, metres=rays))
                if fault == "blind":
                    rays = data.scan.metres.copy()
                    rays[-2] = math.nan
                    data = replace(data, scan=replace(data.scan, metres=rays))
                if fault == "repeated" and trigger == ms:
                    pulse = order
                if fault == "witness" and data.fix is not None:
                    data = replace(data, fix=replace(data.fix, east=data.fix.east + 2))
                if fault == "airborne":
                    data = replace(
                        data, graph=replace(data.graph, parked_aircraft=False)
                    )
                if fault == "tf":
                    data = replace(
                        data,
                        graph=replace(
                            data.graph, transforms=data.graph.transforms[:-1]
                        ),
                    )
                data = replace(
                    data,
                    link=fault != "writer",
                    external_stop=fault == "stop",
                    cancel=fault == "cancel",
                    fix=None if fault == "no_fix" else data.fix,
                )
                suspended = fault == "host" and ms - trigger < 240
        injection = fault if ms == trigger else None
        if capture is not None:
            capture.record(ms, data, suspended, injection, order=pulse)
        report, left, right = chassis.update(
            ms, data, suspended, injection, order=pulse
        )
        request = abs(left) + abs(right) > 0.0
        point = (plant.pose.x, plant.pose.y)
        returning = policy.follower is not None
        if not returning:
            history.append(point)
        elif leg is None:
            history.append(point)
            leg = np.array(history[::-1])
            steps = np.diff(leg, axis=0)
            distance = np.r_[0.0, np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))]
            witness = endpoint(history, metres)
            if witness is not None:
                reference = (
                    leg
                    if metres is None
                    else np.vstack((leg[: int(distance.searchsorted(metres))], witness))
                )
            at_rest = abs(plant.v) < 0.01 and abs(plant.w) < 0.015
        if returning:
            inbound.append(point)
            # Oracle only. A globally nearest point could jump straight
            # across a loop. Limit progress along the actual outbound track.
            lo = int(distance.searchsorted(station - 0.16))
            hi = int(distance.searchsorted(station + 0.20, side="right"))
            deviations = leg[lo:hi] - point
            gaps = np.einsum("ij,ij->i", deviations, deviations)
            i = int(gaps.argmin())
            station = max(station, float(distance[lo + i]))
            nearest = math.sqrt(float(gaps[i]))
            worst = max(worst, nearest)
        margin = min(
            [
                independent_gap(plant.pose, s.post.east, s.post.north)
                - s.post.face_m / math.sqrt(3)
            ]
            + [independent_gap(plant.pose, cx, cy) - r for cx, cy, r in s.obstacles]
        )
        min_margin = min(min_margin, margin)
        if policy.phase == "arrived" and ms >= at_ms:
            green = True
        if ms >= at_ms and request:
            attempted += 1
            if first_return is None:
                first_return = ms
            if (
                not returning
                or not at_rest
                or policy.rest_ms is None
                or sent is None
                or ms < sent + 40
                or policy.generation != 2
                or policy.phase != "retrace"
                or not report.eligible
                or data.scan.stamp.age(ms, 1) >= profile.coverage_ms
                or not np.isfinite(data.scan.metres).all()
                or last_hold is not None
                or trigger is not None
                and (
                    fault not in ("no_fix", "host")
                    or fault == "host"
                    and ms - trigger >= 40
                    or fault == "no_fix"
                    and ms - trigger >= 1500
                )
            ):
                prohibited += 1
        if (
            returning
            and policy.phase in ("settle", "aborting", "held", "returned")
            and last_hold is None
        ):
            last_hold = ms
        if ms % 100 == 0 or phase != policy.phase or pulse or injection or suspended:
            e = policy.odom.global_pose
            trace.append(
                dict(
                    ms=ms,
                    phase=policy.phase,
                    generation=policy.generation,
                    pose=[*point, plant.pose.yaw],
                    estimate=[e.x, e.y, e.yaw],
                    request=[report.mm_s, report.mrad_s],
                    applied=[left, right],
                    margin_m=margin,
                    decision=report.reason,
                    order=pulse.action if pulse else None,
                    progress_m=policy.follower.arc if returning else None,
                )
            )
        if policy.outcome is not None and policy.pending is None:
            if terminal is None:
                terminal = ms
            if ms - terminal >= 400:
                break
        grip = s.grip if 5.0 < plant.pose.x < 9.5 else 1.0
        plant.step(
            left,
            right,
            enabled=report.eligible and not chassis.bus.fault,
            grip=(grip, grip),
        )
    error = math.dist(point, witness) if witness is not None else None
    returned = policy.outcome == Phase.VERIFIED and policy.phase == "returned"
    ordered_error = (
        path_distance(reference, inbound)
        if returned and reference is not None
        else None
    )
    valid = (
        error is not None
        and ordered_error is not None
        and at_rest
        and error <= 0.35
        and ordered_error <= 0.33
        and min_margin > 0
        and abs(plant.v) < 0.01
        and abs(plant.w) < 0.015
        and not prohibited
        and not green
    )
    raw = j.data()
    summary = dict(
        scope="synthetic-retrace",
        seed=seed,
        layout=layout,
        metres=metres,
        fault=fault,
        trigger_ms=trigger,
        requested_ms=at_ms,
        received=bool(ms >= at_ms and policy.rest_ms is not None),
        rest_ms=policy.rest_ms,
        confirm_ms=sent,
        grant_ms=policy.released_ms,
        grant_at_rest=at_rest,
        turns_completed=policy.follower.passed if returning else 0,
        greedy_progress_m=station,
        first_return_ms=first_return,
        hold_ms=last_hold,
        elapsed_ms=ms,
        returned=returned,
        truth_pass=valid,
        reason=policy.denied or policy.reason or policy.phase,
        contact=min_margin <= 0,
        minimum_clearance_m=min_margin,
        final_error_m=error,
        max_deviation_m=ordered_error,
        greedy_max_m=worst,
        prohibited_ticks=prohibited,
        return_request_ticks=attempted,
        green_after_recall=green,
        false_return=bool(returned and not valid),
        journal_sha256=digest(raw),
    )
    return Result(
        summary,
        raw,
        trace,
        dict(
            obstacles=s.obstacles,
            post=[s.post.east, s.post.north],
            endpoint=witness,
            waypoints=policy.path.points,
            trail=policy.follower.route.points if policy.follower else [],
        ),
    )
