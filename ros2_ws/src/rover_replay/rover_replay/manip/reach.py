"""Conservative link-envelope tests and pre-contact/retreat plans for fixtures."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..clock import Stamp
from ..records import finite, identifier, natural
from .arm import Angles, Feedback, Model, Point, Target, offset


@dataclass(frozen=True, slots=True)
class Box:
    lo: Point
    hi: Point

    def __post_init__(self):
        if (
            len(self.lo) != 3
            or len(self.hi) != 3
            or not finite(*self.lo, *self.hi)
            or any(x >= y for x, y in zip(self.lo, self.hi))
        ):
            raise ValueError("invalid box")

    def touches(self, a: Point, b: Point, pad: float) -> bool:
        """Segment vs expanded box. Rounded corners are conservatively squared."""
        near, far = 0.0, 1.0
        for x, y, lo, hi in zip(a, b, self.lo, self.hi):
            if abs(y - x) < 1e-12:
                if x < lo - pad or x > hi + pad:
                    return False
                continue
            u, v = (lo - pad - x) / (y - x), (hi + pad - x) / (y - x)
            near = max(near, min(u, v))
            far = min(far, max(u, v))
            if near > far:
                return False
        return True


def _gap_to_point(p, a, b):
    d = tuple(y - x for x, y in zip(a, b))
    t = sum((x - y) * z for x, y, z in zip(p, a, d)) / sum(x * x for x in d)
    return math.dist(p, offset(a, d, min(1.0, max(0.0, t))))


def _crossing(a, b, c, d):
    # All axes lie in the same vertical plane. The closest point of two
    # closed planar segments is an endpoint unless they cross.
    u = tuple(y - x for x, y in zip(a, b))
    v = tuple(y - x for x, y in zip(c, d))
    w = tuple(x - y for x, y in zip(a, c))

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))

    aa, bb, cc = dot(u, u), dot(u, v), dot(v, v)
    dd, ee = dot(u, w), dot(v, w)
    den = aa * cc - bb * bb
    if den <= 1e-16:
        return False
    return 0 <= bb * ee - cc * dd <= den and 0 <= aa * ee - bb * dd <= den


@dataclass(frozen=True, slots=True)
class Workspace:
    boxes: tuple[Box, ...] = (Box((-0.35, -0.32, 0.0), (0.28, 0.32, 0.09)),)
    floor: float = 0.0
    revision: str = "bench-v1"

    def __post_init__(self):
        identifier(self.revision)
        if (
            not finite(self.floor)
            or not isinstance(self.boxes, tuple)
            or any(not isinstance(b, Box) for b in self.boxes)
        ):
            raise ValueError("invalid workspace")

    def clear(self, arm: Model, q: Angles, margin: float = 0.0) -> bool:
        if not finite(margin) or margin < 0 or not arm.within(q):
            return False
        pose = arm.forward(q)
        a, b, c, d = pose.shoulder, pose.elbow, pose.wrist, pose.tip
        if (
            _crossing(a, b, c, d)
            or min(
                _gap_to_point(a, c, d),
                _gap_to_point(b, c, d),
                _gap_to_point(c, a, b),
                _gap_to_point(d, a, b),
            )
            <= 0.028 + 2 * margin
        ):
            return False
        for x, y, radius in ((a, b, 0.024), (b, c, 0.021), (c, d, 0.004)):
            pad = radius + margin
            if min(x[2], y[2]) <= self.floor + pad or any(
                ob.touches(x, y, pad) for ob in self.boxes
            ):
                return False
        return True

    def sweep(self, arm: Model, start: Angles, end: Angles) -> bool:
        """Certify a linear joint segment with a Lipschitz displacement bound.

        Check a midpoint with the maximum possible excursion added to each
        envelope. Subdivide inconclusive intervals. A very small inconclusive
        interval remains blocked. Quintic time scaling preserves this path.
        """
        if not self.clear(arm, start) or not self.clear(arm, end):
            return False
        radius = arm.upper + arm.lower + arm.tool
        lever = (radius, radius, arm.lower + arm.tool, arm.tool, 0.0)
        pending = [(start, end)]
        while pending:
            x, y = pending.pop()
            mid = tuple((a + b) * 0.5 for a, b in zip(x, y))
            envelope = 0.5 * sum(abs(a - b) * r for a, b, r in zip(x, y, lever))
            if self.clear(arm, mid, envelope):
                continue
            if envelope < 0.00025 or not self.clear(arm, mid):
                return False
            pending.extend(((x, mid), (mid, y)))
        return True


@dataclass(frozen=True, slots=True)
class Interlock:
    generation: int
    base_stamp: Stamp
    stationary_since: int
    tool_id: str
    workspace_revision: str
    base_stationary: bool
    hold_confirmed: bool
    reference_checked: bool
    base_permit: bool = False
    stop: bool = False

    def check(self, ms, epoch, tool, workspace):
        natural(self.generation, 1)
        if (
            self.stop is not False
            or self.base_permit is not False
            or self.base_stationary is not True
            or self.hold_confirmed is not True
            or self.reference_checked is not True
            or self.tool_id != identifier(tool)
            or self.workspace_revision != workspace.revision
            or self.base_stamp.age(ms, epoch) >= 60
            or self.base_stamp.ms - natural(self.stationary_since) < 200
        ):
            raise ValueError("arm_interlock")


@dataclass(frozen=True, slots=True)
class Reach:
    generation: int
    points: tuple[Angles, ...]
    contact_index: int
    duration_s: float

    @property
    def contact(self):
        return self.points[self.contact_index]

    @property
    def exit(self):
        return self.points[-1]


def plan(
    arm: Model,
    world: Workspace,
    feedback: Feedback,
    interlock: Interlock,
    goal: Target,
    ms: int,
    epoch: int,
    tool: str,
    approach_m: float = 0.035,
) -> Reach:
    q = arm.measured(feedback, ms, epoch)
    interlock.check(ms, epoch, tool, world)
    if not finite(approach_m) or not 0.012 <= approach_m <= 0.120:
        raise ValueError("missing_retreat")
    count = math.ceil(approach_m / 0.004)
    targets = [
        replace(
            goal, point=offset(goal.point, goal.axis, -approach_m * (1 - k / count))
        )
        for k in range(count + 1)
    ]
    for pre in arm.solutions(targets[0], q):
        if not world.sweep(arm, q, pre):
            continue
        steps = [q, pre]
        for target in targets[1:]:
            options = arm.solutions(target, steps[-1])
            if not options:
                break
            nxt = options[0]
            if max(
                abs(a - b) for a, b in zip(nxt, steps[-1])
            ) > 0.18 or not world.sweep(arm, steps[-1], nxt):
                break
            steps.append(nxt)
        else:
            # Retreat is the validated reverse path up to the stand-off point.
            # Rechecking the world and support state is required at execution.
            contact = len(steps) - 1
            steps.extend(steps[-2:0:-1])
            duration = sum(arm.minimum_duration(a, b) for a, b in zip(steps, steps[1:]))
            return Reach(interlock.generation, tuple(steps), contact, duration)
    raise ValueError("reposition_or_refuse")


def monitor(
    arm: Model,
    world: Workspace,
    path: Reach,
    index: int,
    actual: Feedback,
    interlock: Interlock,
    ms: int,
    epoch: int,
    tool: str,
    previous_seq: int,
    *,
    tolerance_rad=0.012,
):
    """Check a fresh checkpoint. Never advance from integrated position alone."""
    interlock.check(ms, epoch, tool, world)
    q = arm.measured(actual, ms, epoch, previous_seq)
    natural(index, 0, len(path.points) - 1)
    if (
        path.generation != interlock.generation
        or not finite(tolerance_rad)
        or not 0 < tolerance_rad <= 0.025
        or max(abs(a - b) for a, b in zip(q, path.points[index])) > tolerance_rad
    ):
        raise ValueError("following_error")
    if not world.clear(arm, q) or (
        index < len(path.points) - 1 and not world.sweep(arm, q, path.points[index + 1])
    ):
        raise ValueError("path_changed")
    return arm.forward(q)
