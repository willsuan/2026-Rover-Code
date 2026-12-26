"""Nearest release candidates from a conservative planar footprint model.

All coordinates and lengths in this module are in millimetres in the release
frame. The caller must still run the original independent footprint check.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, sqrt

import numpy as np
from arm_futures import candidates as C
from grip_depth import placement
from grip_depth.contact import DESTINATION

RADIUS = 19.999
HAND = 38.999
MARGIN = 0.02
MAX_EDGES = 512
MAX_BOXES = 2048
MAX_CHECKS = 12


@dataclass(frozen=True)
class Domain:
    """Each disk is [center_x, center_y, radius]. Boxes are [x0,y0,x1,y1]."""

    disks: np.ndarray
    boxes: np.ndarray
    supported: bool = True

    def __post_init__(self):
        if (
            self.disks.shape != (2, 3)
            or self.boxes.ndim != 2
            or self.boxes.shape[1] != 4
            or not np.isfinite(self.disks).all()
            or not np.isfinite(self.boxes).all()
            or (self.disks[:, 2] <= 0).any()
            or (self.boxes[:, :2] >= self.boxes[:, 2:]).any()
        ):
            raise ValueError("invalid release domain")

    def contains(self, point):
        if (
            not self.supported
            or np.shape(point) != (2,)
            or not np.isfinite(point).all()
        ):
            return False
        p = np.asarray(point)
        # Expanded rectangles use open interiors. Their boundary still has
        # positive clearance relative to the separate original screen.
        inside = np.all((p > self.boxes[:, :2]) & (p < self.boxes[:, 2:]), axis=1)
        return bool(
            not inside.any()
            and np.all(
                np.linalg.norm(p - self.disks[:, :2], axis=1) <= self.disks[:, 2] + 1e-9
            )
        )


def domain(release, poses, obstacles):
    """Convert each measured point into forbidden local command rectangles."""
    if (
        not release.proposed
        or len(poses) != 3
        or poses[0] != (0.0, release.choice.pick)
        or obstacles.ndim != 2
        or obstacles.shape[1] != 2
        or not np.isfinite(obstacles).all()
    ):
        raise ValueError("invalid placement inputs")
    axes = C.axes(release)
    turn = release.landing.turn_rad
    offset = 1000 * (axes @ placement.adjustment(release.choice.pick, turn))
    disks = np.array([[0.0, 0.0, RADIUS], [-offset[0], -offset[1], HAND]])
    measured = 1000 * ((obstacles - DESTINATION[:2]) @ axes.T)
    rectangles = []
    supported = True
    for delta, alt in poses:
        adjustment = 1000 * (axes @ placement.adjustment(alt, turn))
        supported &= hypot(*adjustment) <= 39.0
        local = measured - [1000 * delta, 0.0]
        # The rotated receiving footprint is fixed because the heading is
        # fixed. Translating it by q is equivalent to translating each
        # observed point by -q before testing its four component rectangles.
        shapes = (
            ((0.0, 0.0), (114.0, 36.0)),
            ((134.0, 0.0), (60.0, 32.0)),
            ((197.0, -12.0), (54.0, 114.0)),
            (adjustment, (43.0, 67.0)),
        )
        for center, half in shapes:
            p = local - center
            size = np.asarray(half) + MARGIN
            near = np.all(np.abs(p) <= size + RADIUS, axis=1)
            rectangles.append(np.column_stack((p[near] - size, p[near] + size)))
    boxes = np.unique(np.concatenate(rectangles), axis=0)
    return Domain(disks, boxes, supported)


def circle_intersections(disks):
    """Intersection points of two circle boundaries, including tangency."""
    a, b = disks
    delta = b[:2] - a[:2]
    d = hypot(*delta)
    if d == 0.0 or d > a[2] + b[2] or d < abs(a[2] - b[2]):
        return []
    axis = delta / d
    u = (a[2] ** 2 - b[2] ** 2 + d * d) / (2 * d)
    h = sqrt(max(0.0, a[2] ** 2 - u * u))
    center = a[:2] + u * axis
    orth = np.array([-axis[1], axis[0]]) * h
    return [center + orth, center - orth]


def free_interval(wanted, low, high, intervals):
    """Closest point in [low, high] outside sorted open intervals, if any."""
    if low > high:
        return None
    x = float(np.clip(wanted, low, high))
    if not len(intervals):
        return x
    left = intervals[:, 0]
    right = np.maximum.accumulate(intervals[:, 1])
    j = np.searchsorted(left, x, side="left") - 1
    if j < 0 or right[j] <= x:
        return x
    # The component covering x starts at the last gap and ends at the
    # next one. Touching open intervals leave their shared endpoint free.
    starts = np.r_[0, np.flatnonzero(left[1:] >= right[:-1]) + 1, len(left)]
    group = np.searchsorted(starts, j, side="right") - 1
    a = left[starts[group]]
    b = right[starts[group + 1] - 1]
    legal = [v for v in (a, b) if low <= v <= high]
    return min(legal, key=lambda v: abs(v - wanted)) if legal else None


def on_line(x, wanted, disks, boxes):
    """Nearest remaining y on a vertical boundary after clipping both disks."""
    q = disks[:, 2] ** 2 - (disks[:, 0] - x) ** 2
    if q.min() < -1e-10:
        return None
    dy = np.sqrt(np.maximum(0, q))
    low = (disks[:, 1] - dy).max()
    high = (disks[:, 1] + dy).min()
    selected = (boxes[:, 0] < x) & (x < boxes[:, 2])
    return free_interval(wanted, low, high, boxes[selected][:, [1, 3]])


def nearest(space, requested):
    """Distance-ordered proposals and diagnostic status.

    A closest point is the target itself, a radial projection, a circle
    intersection or a point on a box edge. For each x or y boundary solve
    the remaining one-dimensional constrained problem. No path claim follows
    from endpoint feasibility. The independent screen can reject every point.
    """
    point = np.asarray(requested, float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("invalid local release")
    if not space.supported:
        return [], "anchor_limit"
    if space.contains(point):
        return [point], "inside"
    disks, boxes = space.disks, space.boxes
    if len(boxes) > MAX_BOXES:
        return [], "box_budget"
    points = circle_intersections(disks)
    for disk in disks:
        center = disk[:2]
        d = point - center
        length = hypot(*d)
        if length > 0:
            points.append(center + disk[2] * (d / length))
        else:
            points.extend(center + disk[2] * np.concatenate((np.eye(2), -np.eye(2))))
    lines = 0
    for axis in (0, 1):
        order = [axis, 1 - axis]
        circles = disks[:, [*order, 2]]
        rects = boxes[:, [*order, axis + 2, 3 - axis]]
        rects = rects[np.argsort(rects[:, 1], kind="stable")]
        values = np.unique(rects[:, [0, 2]])
        relevant = values[
            (values >= (circles[:, 0] - circles[:, 2]).max())
            & (values <= (circles[:, 0] + circles[:, 2]).min())
        ]
        lines += len(relevant)
        if lines > MAX_EDGES:
            return [], "edge_budget"
        for value in relevant:
            y = on_line(value, point[1 - axis], circles, rects)
            if y is not None:
                points.append(np.array([value, y])[order])
    valid = [q for q in points if space.contains(q)]
    if not valid:
        return [], "empty"
    candidates = np.unique(valid, axis=0)
    distance = np.square(candidates - point).sum(axis=1)
    return list(candidates[np.argsort(distance, kind="stable")]), "boundary"
