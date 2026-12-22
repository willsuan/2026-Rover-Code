"""Synthetic cold starts, virtual lifecycle checks and exact goal cancellation."""

from __future__ import annotations

import math

from action_msgs.msg import GoalInfo, GoalStatus
from action_msgs.srv import CancelGoal
from nav2_msgs.action import NavigateToPose

from .exchange_check import require
from .geodesy import Geodetic
from .geometry import Pose
from .nav_codec import (
    Codec,
    DATUM,
    VirtualAction,
    from_ll,
    graph,
    lifecycle,
    make_grid,
    pose_message,
    read_grid,
    stamp,
    uuid,
)
from .records import natural

BLOCKS = {
    "datum": "datum_revision",
    "axis": "conversion_mismatch",
    "inactive": "lifecycle",
    "duplicate_tf": "tf_ownership",
    "missing_tf": "tf_ownership",
    "stale_tf": "tf_age",
    "clock": "clock_or_aircraft",
    "aircraft": "clock_or_aircraft",
    "no_coverage": "costmap_input",
    "grid": "grid_contract",
    "frame": "goal_frame_or_time",
    "stale": "goal_frame_or_time",
    "orientation": "goal_pose",
    "zero": "zero_id",
    "tree": "non_fixture_tree",
}
INTERRUPTS = {
    "tf_loss": "tf_ownership",
    "localization": "localization",
    "timeout": "deadline",
}
GOAL = Geodetic(40.000055, -104.99986, 1600.0)


def cancel_request(ident):
    return CancelGoal.Request(goal_info=GoalInfo(goal_id=ident))


def case(index, mode):
    natural(index, 1, 1_000_000)
    if mode not in (*BLOCKS, *INTERRUPTS, "cancel", "finish"):
        raise ValueError("exercise mode")
    codec = Codec()
    current = Pose(2.0, 2.0 + 0.25 * math.sin(index), 0.05 * math.cos(index))
    begin = 500

    def report(reason, accepted, **extra):
        return dict(
            index=index,
            mode=mode,
            accepted=accepted,
            reason=reason,
            cdr_messages=sum(codec.counts.values()),
            cdr_bytes=codec.size,
            types=dict(codec.counts),
            **extra,
        )

    try:
        active = lifecycle(codec, mode)
        ready = graph(codec, begin, current, active, mode)
        ready.check(DATUM)
        grid = make_grid(begin)
        if mode == "grid":
            grid.header.frame_id = "odom"
        action = VirtualAction(codec, read_grid(codec(grid), begin))
        x, y, z = from_ll(codec, GOAL, "wrong" if mode == "datum" else DATUM, mode)
        if abs(z) > 0.01:
            raise ValueError("off_plane")
    except ValueError as exc:
        if BLOCKS.get(mode) != str(exc):
            raise
        return report(str(exc), False)
    target = pose_message(Pose(x, y, 0.0), begin)
    ident = uuid(index)
    if mode == "frame":
        target.header.frame_id = "odom"
    if mode == "stale":
        target.header.stamp = stamp(begin - 1)
    if mode == "orientation":
        target.pose.orientation.w = 0.0
    if mode == "zero":
        ident.uuid = [0] * 16
    goal = NavigateToPose.Goal(
        pose=target, behavior_tree="outside" if mode == "tree" else ""
    )
    request = NavigateToPose.Impl.SendGoalService.Request(goal_id=ident, goal=goal)
    response = action.send(request, begin, current, ready)
    if mode in BLOCKS:
        require(
            not response.accepted
            and action.reason == BLOCKS[mode]
            and action.nav.goal is None,
            "accepted invalid request",
        )
        return report(action.reason, False)
    require(
        response.accepted and response.stamp == stamp(begin), "valid request rejected"
    )
    require(
        not action.send(request, begin, current, ready).accepted, "duplicate accepted"
    )
    other = action.cancel(cancel_request(uuid(index + 1)))
    require(
        other.return_code == CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID
        and not other.goals_canceling,
        "wrong goal affected",
    )
    require(
        action.cancel(CancelGoal.Request()).return_code
        == CancelGoal.Response.ERROR_REJECTED,
        "wildcard cancel",
    )
    path = action.nav.plan
    distance = 0.0
    for tick in range(601):
        ms = begin + 100 * tick
        if tick == 4 and mode == "cancel":
            request = cancel_request(ident)
            response = action.cancel(request)
            require(
                response.return_code == CancelGoal.Response.ERROR_NONE
                and len(response.goals_canceling) == 1
                and response.goals_canceling[0].goal_id == ident
                and action.state == GoalStatus.STATUS_CANCELING,
                "cancel response",
            )
            action.complete_cancel(ms, current, ready)
            require(
                action.cancel(request).return_code
                == CancelGoal.Response.ERROR_GOAL_TERMINATED,
                "repeat cancel",
            )
            break
        fault = mode if tick == 4 else ""
        if fault == "timeout":
            ms = begin + 60000
        ready = graph(
            codec, ms, current, active, "missing_tf" if fault == "tf_loss" else ""
        )
        proposal = action.update(
            ms, current, ready, "lost" if fault == "localization" else "ok"
        )
        if action.state != GoalStatus.STATUS_EXECUTING:
            require(not proposal.speed and not proposal.yaw_rate, "nonzero terminal")
            break
        current = current.integrate(proposal.speed, proposal.yaw_rate, 0.1)
        distance += abs(proposal.speed) * 0.1
    response = action.result(
        NavigateToPose.Impl.GetResultService.Request(goal_id=ident)
    )
    expected = (
        GoalStatus.STATUS_ABORTED
        if mode in INTERRUPTS
        else (
            GoalStatus.STATUS_SUCCEEDED
            if mode == "finish"
            else GoalStatus.STATUS_CANCELED
        )
    )
    require(
        response.status == expected
        and action.reason
        == INTERRUPTS.get(mode, "staged" if mode == "finish" else "canceled"),
        "unexpected result",
    )
    for k in range(10):
        idle = action.nav.update(ms + 100 * (k + 1), current, ready, "ok")
        require(
            not idle.speed and not idle.yaw_rate and not action.nav.goal,
            "terminal restart",
        )
    return report(
        action.reason,
        True,
        status=response.status,
        tracking_ms=ms - begin,
        planned_m=path.length_m,
        integrated_m=distance,
        residual_m=math.dist((current.x, current.y), (x, y)),
    )


def rehearse(starts=20):
    natural(starts, 1, 100)
    cases = [case(k + 1, "cancel") for k in range(starts)]
    cases.extend(
        case(k + starts + 1, mode)
        for k, mode in enumerate((*BLOCKS, *INTERRUPTS, "finish"))
    )
    return dict(
        scope="offline-generated-ros-types",
        middleware=False,
        physical=False,
        clean_cancels=starts,
        rejected=len(BLOCKS),
        aborted=len(INTERRUPTS),
        staged=1,
        cdr_messages=sum(x["cdr_messages"] for x in cases),
        cdr_bytes=sum(x["cdr_bytes"] for x in cases),
        cases=cases,
    )
