"""Small ROS 2 Humble service and action fixtures with no middleware graph."""

from __future__ import annotations

from array import array
from collections import Counter
import math

import numpy as np
from action_msgs.msg import GoalInfo, GoalStatus
from action_msgs.srv import CancelGoal
from builtin_interfaces.msg import Time, Duration
from geographic_msgs.msg import GeoPoint
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.serialization import serialize_message, deserialize_message
from robot_localization.srv import FromLL
from std_msgs.msg import Header
from tf2_msgs.msg import TFMessage
from unique_identifier_msgs.msg import UUID

from .camera import Rig
from .exchange import time_fields
from .exchange_check import millis
from .geodesy import Datum, Geodetic
from .navigation import Graph, Navigator
from .planning import Terrain
from .records import finite, natural

DATUM = "local-enu-v1"
ANCHOR = Geodetic(40.0, -105.0, 1600.0)
CONTROL = Geodetic(40.00007, -104.9998, 1602.0)
CONTROL_ENU = (17.08304, 7.77440, 1.99997)
NODES = ("planner", "controller", "navigator", "localizer")
EDGES = {
    ("map", "odom"): ("map_to_odom", "global_filter"),
    ("odom", "base_link"): ("odom_to_base", "local_filter"),
    ("base_link", "front_left_optical"): ("left_optical", "fixture_rig"),
}


def stamp(ms):
    return Time(**time_fields(ms))


def header(frame, ms):
    return Header(stamp=stamp(ms), frame_id=frame)


def uuid(run):
    natural(run, 1, 2**32 - 1)
    return UUID(uuid=list(run.to_bytes(16, "big")))


def quaternion(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def pose_message(pose, ms):
    msg = PoseStamped(header=header("map", ms))
    msg.pose.position = Point(x=float(pose.x), y=float(pose.y))
    msg.pose.orientation = quaternion(pose.yaw)
    return msg


class Codec:
    """The peer and caller communicate only by serializing generated messages."""

    def __init__(self):
        self.counts = Counter()
        self.size = 0

    def __call__(self, msg):
        raw = serialize_message(msg)
        received = deserialize_message(raw, type(msg))
        self.counts[type(msg).__name__] += 1
        self.size += len(raw)
        return received


def from_ll(codec, point, revision, fault=""):
    datum = Datum(ANCHOR, DATUM)

    def convert(p):
        query = codec(
            FromLL.Request(
                ll_point=GeoPoint(
                    latitude=p.lat_deg, longitude=p.lon_deg, altitude=p.ellipsoid_m
                )
            )
        )
        ll = query.ll_point
        x, y, z = datum.from_ll(
            Geodetic(ll.latitude, ll.longitude, ll.altitude), revision
        )
        if fault == "axis":
            x, y = y, x
        reply = codec(FromLL.Response(map_point=Point(x=x, y=y, z=z))).map_point
        return reply.x, reply.y, reply.z

    # Check an off-origin point to expose swapped axes or an incorrect scale.
    if math.dist(convert(CONTROL), CONTROL_ENU) > 0.001:
        raise ValueError("conversion_mismatch")
    return convert(point)


def make_grid(ms):
    g = OccupancyGrid(header=header("map", ms))
    g.info.resolution = 0.125
    g.info.height = 84
    g.info.width = 124
    g.info.origin.orientation.w = 1.0
    occupied = np.zeros((g.info.height, g.info.width), np.int8)
    occupied[19:47, 48:55] = 100
    g.data = array("b", occupied.tobytes())
    return g


def read_grid(grid, now):
    meta = grid.info
    if (
        grid.header.frame_id != "map"
        or millis(grid.header.stamp) != now
        or meta.width != 124
        or meta.height != 84
        or meta.resolution != 0.125
        or meta.origin.position != Point()
        or meta.origin.orientation != Quaternion(w=1.0)
        or len(grid.data) != meta.width * meta.height
        or not np.isin(grid.data, [-1, 0, 100]).all()
    ):
        raise ValueError("grid_contract")
    blocked = np.asarray(grid.data).reshape(meta.height, meta.width) != 0
    # The OccupancyGrid origin is a corner. Terrain's origin is a cell center.
    return Terrain(
        np.zeros(blocked.shape),
        blocked,
        meta.resolution,
        (0.5 * meta.resolution,) * 2,
        0.81,
    )


def lifecycle(codec, fault):
    active = []
    for name in NODES:
        codec(GetState.Request())
        ready = not (fault == "inactive" and name == "controller")
        state = State(
            id=State.PRIMARY_STATE_ACTIVE if ready else State.PRIMARY_STATE_INACTIVE,
            label="active" if ready else "inactive",
        )
        response = codec(GetState.Response(current_state=state))
        if (
            response.current_state.id == State.PRIMARY_STATE_ACTIVE
            and response.current_state.label == "active"
        ):
            active.append(name)
    return tuple(active)


def transforms(codec, now, pose, fault=""):
    members = []
    for pair, (_, owner) in EDGES.items():
        parent, child = pair
        t = TransformStamped(header=header(parent, now), child_frame_id=child)
        t.transform.rotation.w = 1.0
        if child == "base_link":
            t.transform.translation.x = float(pose.x)
            t.transform.translation.y = float(pose.y)
            t.transform.rotation = quaternion(pose.yaw)
            if fault == "missing_tf":
                continue
            if fault == "stale_tf":
                t.header.stamp = stamp(now - 120)
        if child == "front_left_optical":
            rig = Rig()
            t.transform.translation.x = rig.mount.x
            t.transform.translation.y = rig.mount.y
            t.transform.translation.z = rig.height_m
            t.transform.rotation = Quaternion(x=-0.5, y=0.5, z=-0.5, w=0.5)
        members.append((owner, t))
        if fault == "duplicate_tf" and child == "odom":
            members.append(("second_filter", t))
    out = []
    for writer, t in members:
        sample = codec(TFMessage(transforms=[t])).transforms[0]
        pair = sample.header.frame_id, sample.child_frame_id
        if not 0 <= now - millis(sample.header.stamp) < 100:
            raise ValueError("tf_age")
        if pair not in EDGES:
            raise ValueError("unknown_frame")
        out.append((EDGES[pair][0], writer))
    return tuple(out)


def graph(codec, now, pose, active, fault=""):
    return Graph(
        DATUM,
        active,
        transforms(codec, now, pose, fault),
        "wall" if fault == "clock" else "virtual_ms",
        fault != "no_coverage",
        fault != "aircraft",
    )


class VirtualAction:
    """One-goal fixture for the exact-ID subset of NavigateToPose and CancelGoal."""

    def __init__(self, codec, terrain):
        self.codec = codec
        self.nav = Navigator(terrain)
        self.goal_id = None
        self.reason = "idle"
        self.state = GoalStatus.STATUS_UNKNOWN
        self.accepted_ms = None

    def send(self, request, now, start, ready):
        query = self.codec(request)
        goal = query.goal
        target = goal.pose.pose.position
        rot = goal.pose.pose.orientation
        ident = bytes(query.goal_id.uuid)
        accepted = False
        try:
            if self.goal_id is not None:
                raise ValueError("used_session")
            if not any(ident):
                raise ValueError("zero_id")
            if goal.behavior_tree:
                raise ValueError("non_fixture_tree")
            if (
                goal.pose.header.frame_id != "map"
                or millis(goal.pose.header.stamp) != now
            ):
                raise ValueError("goal_frame_or_time")
            if (
                not finite(target.x, target.y, target.z, rot.x, rot.y, rot.z, rot.w)
                or target.z
                or rot.x
                or rot.y
                or abs(rot.z**2 + rot.w**2 - 1) > 1e-8
            ):
                raise ValueError("goal_pose")
            yaw = 2 * math.atan2(rot.z, rot.w)
            self.nav.start(
                now,
                ident.hex(),
                start,
                (target.x, target.y),
                ready,
                timeout_ms=60000,
                final_yaw=yaw,
            )
            accepted = True
            self.goal_id = query.goal_id
            self.target = target.x, target.y
            self.accepted_ms = now
            self.state = GoalStatus.STATUS_EXECUTING
            self.reason = "tracking"
        except ValueError as exc:
            if self.goal_id is None:
                self.reason = str(exc)
        return self.codec(
            NavigateToPose.Impl.SendGoalService.Response(
                accepted=accepted, stamp=stamp(now if accepted else 0)
            )
        )

    def update(self, ms, current, ready, health="ok"):
        if self.state != GoalStatus.STATUS_EXECUTING:
            raise ValueError("inactive action")
        proposal = self.nav.update(ms, current, ready, health)
        if not self.nav.goal:
            self.reason = proposal.state
            self.state = (
                GoalStatus.STATUS_SUCCEEDED
                if self.reason == "staged"
                else GoalStatus.STATUS_ABORTED
            )
            return proposal
        remaining = math.dist((current.x, current.y), self.target)
        # A kinematic estimate at an assumed travel speed, never an ETA guarantee.
        feedback = NavigateToPose.Feedback(
            current_pose=pose_message(current, ms),
            navigation_time=Duration(**time_fields(ms - self.accepted_ms)),
            estimated_time_remaining=Duration(
                **time_fields(round(remaining / 0.55 * 1000))
            ),
            distance_remaining=float(remaining),
            number_of_recoveries=0,
        )
        view = self.codec(
            NavigateToPose.Impl.FeedbackMessage(goal_id=self.goal_id, feedback=feedback)
        )
        if (
            view.goal_id != self.goal_id
            or abs(view.feedback.distance_remaining - remaining) > 1e-4
        ):
            raise ValueError("feedback_mismatch")
        return proposal

    def cancel(self, request):
        candidate = self.codec(request).goal_info
        status = CancelGoal.Response
        targets = []
        if not any(candidate.goal_id.uuid) or candidate.stamp != Time():
            code = status.ERROR_REJECTED
        elif candidate.goal_id != self.goal_id:
            code = status.ERROR_UNKNOWN_GOAL_ID
        elif self.state != GoalStatus.STATUS_EXECUTING:
            code = status.ERROR_GOAL_TERMINATED
        elif self.nav.cancel(bytes(self.goal_id.uuid).hex()):
            code = status.ERROR_NONE
            self.state = GoalStatus.STATUS_CANCELING
            targets = [GoalInfo(goal_id=self.goal_id, stamp=stamp(self.accepted_ms))]
        else:
            code = status.ERROR_REJECTED
        return self.codec(status(return_code=code, goals_canceling=targets))

    def complete_cancel(self, ms, pose, ready):
        if self.state != GoalStatus.STATUS_CANCELING:
            raise ValueError("cancel_pending")
        proposal = self.nav.update(ms, pose, ready, "ok")
        if proposal.state != "canceled" or proposal.speed or proposal.yaw_rate:
            raise ValueError("resumed")
        self.state = GoalStatus.STATUS_CANCELED
        self.reason = "canceled"

    def result(self, request):
        req = self.codec(request)
        if req.goal_id != self.goal_id:
            raise ValueError("unknown_goal")
        if self.state not in (
            GoalStatus.STATUS_ABORTED,
            GoalStatus.STATUS_CANCELED,
            GoalStatus.STATUS_SUCCEEDED,
        ):
            raise ValueError("pending")
        return self.codec(
            NavigateToPose.Impl.GetResultService.Response(
                status=self.state, result=NavigateToPose.Result()
            )
        )
