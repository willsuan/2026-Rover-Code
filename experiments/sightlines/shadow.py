"""Continuous shadow area on a printed mark. Lengths are in millimetres."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import product
from math import cos, sin, tau, sqrt, hypot, isfinite

import numpy as np

from table_witness.fixture import marker

Point = tuple[float, float]
Polygon = tuple[Point, ...]
# The first and last ink cells span the entire 36 mm width.
SIDE = 36.0
SLACK = 1e-9
SIGNS = np.array(list(product((-1, 1), repeat=3)))
EDGES = [(i, j) for i in range(8) for j in range(i) if (i ^ j) in (1, 2, 4)]


def hull(points):
    """Andrew's monotone chain, with collinear edge points removed."""
    ordered = sorted(set(points))
    if len(ordered) < 3:
        return ()

    def chain(source):
        out = []
        for x, y in source:
            while len(out) >= 2:
                a, b = out[-2]
                c, d = out[-1]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                out.pop()
            out.append((x, y))
        return out[:-1]

    ring = tuple(chain(ordered) + chain(reversed(ordered)))
    return ring if len(ring) >= 3 else ()


def clip(poly: Polygon, a: float, b: float, c: float) -> Polygon:
    """Intersect a convex ring with a x + b y + c >= 0."""
    if not poly:
        return ()
    out = []
    u, v = poly[-1]
    s = a * u + b * v + c
    for x, y in poly:
        t = a * x + b * y + c
        if s * t < 0:
            f = s / (s - t)
            out.append((u + f * (x - u), v + f * (y - v)))
        if t >= 0:
            out.append((x, y))
        s, u, v = t, x, y
    return tuple(out) if len(out) >= 3 else ()


def intersect(poly: Polygon, mask: Polygon) -> Polygon:
    if not mask or area(mask) <= 1e-10:
        return ()
    u, v = mask[-1]
    for x, y in mask:
        poly = clip(poly, v - y, x - u, u * y - v * x)
        if not poly:
            return ()
        u, v = x, y
    return poly


def area(poly):
    if not poly:
        return 0.0
    u, v = poly[-1]
    result = 0.0
    for x, y in poly:
        result += u * y - v * x
        u, v = x, y
    return max(0.0, result / 2)


def trim(poly, bounds):
    lo, r, b, t = bounds
    for a, d, c in ((1, 0, -lo), (-1, 0, r), (0, 1, -b), (0, -1, t)):
        poly = clip(poly, a, d, c)
        if not poly:
            break
    return poly


def region(poly):
    return trim(poly, (0, SIDE, 0, SIDE))


def blank(code):
    if type(code) is not int or code not in range(40, 50):
        raise ValueError("unknown table mark")
    cells = marker(code).reshape(6, 20, 6, 20)
    if not np.array_equal(cells.min((1, 3)), cells.max((1, 3))):
        raise ValueError("nonuniform cell")
    return tuple(
        (6 * i, 6 * i + 6, 6 * j, 6 * j + 6)
        for j in range(6)
        for i in range(6)
        if cells[j, 0, i, 0] != 0
    )


def fraction(shadows, white):
    """Inclusion-exclusion over at most four convex solids, then exclude white."""
    parts = []
    for s in shadows:
        if not s:
            continue
        contributions = [(s, 1)]
        for ring, sign in parts:
            common = intersect(ring, s)
            if common:
                contributions.append((common, -sign))
        parts.extend(contributions)
    value = sum(
        sign * (area(p) - sum(area(trim(p, cell)) for cell in white))
        for p, sign in parts
    )
    ratio = value / ((36 - len(white)) * 36)
    if not isfinite(ratio) or not -SLACK <= ratio <= 1 + SLACK:
        raise ArithmeticError("shadow area out of range")
    return max(0.0, min(1.0, ratio))


def array(v, shape):
    a = np.asarray(v, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("incorrect geometry")
    return a


def rotation(q):
    mat = array(q, (3, 3))
    if (
        not np.allclose(mat.T @ mat, np.eye(3), atol=1e-8, rtol=0)
        or np.linalg.det(mat) < 0
    ):
        raise ValueError("invalid body rotation")
    return mat


def vertices(box, floor):
    """Clip a box above the floor while preserving all surviving extremes."""
    center = array(box["center"], (3,))
    half = array(box["half"], (3,))
    if np.min(half) <= 0:
        raise ValueError("empty box")
    points = center + (SIGNS * half) @ rotation(box["axes"]).T
    if points[:, 2].max() <= floor:
        return np.empty((0, 3))
    out = list(points[points[:, 2] >= floor])
    for i, j in EDGES:
        a, b = points[i], points[j]
        if (a[2] - floor) * (b[2] - floor) < 0:
            p = a + (b - a) * ((floor - a[2]) / (b[2] - a[2]))
            p[2] = floor
            out.append(p)
    return np.array(out)


@dataclass(frozen=True)
class Shadow:
    # Each entry is a projected vertex in the plane of the print.
    # s = x + k dx and t = y + k dy for a local horizontal camera shift.
    points: tuple[tuple[float, float, float], ...]

    def at(self, x, y):
        return region(hull((u + k * x, v + k * y) for u, v, k in self.points))


@dataclass(frozen=True)
class Sight:
    solids: tuple[Shadow, ...]
    white: tuple
    basis: tuple[Point, Point]

    @classmethod
    def build(cls, boxes, eye, corners, code):
        if not 0 <= len(boxes) <= 4:
            raise ValueError("at most four foreground solids")
        c = array(eye, (3,))
        p = array(corners, (4, 3))
        if (
            np.ptp(p[:, 2]) > 1e-9
            or np.max(abs(p[0] + p[2] - p[1] - p[3])) > 1e-8
            or c[2] <= max(0, p[0, 2])
        ):
            raise ValueError("invalid print plane or eye")
        basis = (p[[1, 3], :2] - p[0, :2]) / SIDE
        if np.max(abs(basis @ basis.T - np.eye(2))) > 1e-8:
            raise ValueError("expected 36 mm square")
        footprint = []
        for box in boxes:
            pts = vertices(box, max(0.0, p[0, 2]))
            if not len(pts):
                continue
            if pts[:, 2].max() >= c[2] - 1e-6:
                raise ValueError("eye height must exceed all shadow casters")
            k = (p[0, 2] - pts[:, 2]) / (c[2] - pts[:, 2])
            xy = (pts[:, :2] + k[:, None] * (c[:2] - pts[:, :2]) - p[0, :2]) @ basis.T
            footprint.append(
                Shadow(tuple(map(tuple, np.column_stack((xy, k)).tolist())))
            )
        return cls(tuple(footprint), blank(code), tuple(map(tuple, basis.tolist())))

    def local(self, shift):
        x, y = shift
        return tuple(a * x + b * y for a, b in self.basis)

    def world(self, local):
        x, y = local
        (a, b), (c, d) = self.basis
        return (a * x + c * y, b * x + d * y)

    def fixed(self, shift=(0.0, 0.0)):
        x, y = self.local(shift)
        return self._cost(x, y)

    def _cost(self, x, y):
        if not (isfinite(x) and isfinite(y)):
            raise ValueError("invalid displacement")
        return fraction((s.at(x, y) for s in self.solids), self.white)

    def _bound(self, lo, r, b, t):
        def shadow(s):
            inside = s.at(lo, b)
            for x, y in ((r, t), (lo, t), (r, b)):
                if not inside:
                    return ()
                inside = intersect(inside, s.at(x, y))
            return inside

        return fraction((shadow(s) for s in self.solids), self.white)

    def optimize(self, radius, *, gap=0.0025, budget=4096, seeds=()):
        """Best-first search on a disk, with a bound for every untested point."""
        if (
            not isfinite(radius)
            or not 0 <= radius <= 200
            or not 2 * SLACK < gap < 1
            or type(budget) is not int
            or budget < 1
        ):
            raise ValueError("invalid search budget")
        best = (self._cost(0.0, 0.0), 0.0, 0.0, 0.0)
        queue = []
        nodes = 0
        probes = 1

        def sample(x, y):
            nonlocal best, probes
            r = hypot(x, y)
            if r > radius:
                x, y = x * radius / r, y * radius / r
                r = radius
            probes += 1
            val = self._cost(x, y)
            # Roundoff-level ties favor less movement.
            if val < best[0] - 1e-12 or (val <= best[0] and r < best[1]):
                best = (val, r, x, y)

        def visit(lo, r, b, t):
            nonlocal nodes
            dx, dy = max(lo, 0, -r), max(b, 0, -t)
            if hypot(dx, dy) > radius + 1e-12:
                return
            xm = sqrt(max(0.0, radius * radius - dy * dy))
            ym = sqrt(max(0.0, radius * radius - dx * dx))
            lo, r, b, t = max(lo, -xm), min(r, xm), max(b, -ym), min(t, ym)
            if r < lo or t < b:
                return
            nodes += 1
            sample((lo + r) / 2, (b + t) / 2)
            lower = self._bound(lo, r, b, t)
            if lower < best[0] + SLACK:
                heappush(queue, (lower, lo, r, b, t))

        for trial in seeds:
            if hypot(*trial) > radius + 1e-8:
                raise ValueError("seed exceeds travel limit")
            sample(*self.local(trial))
        if radius and best[0] > SLACK:
            for i in range(16):
                sample(radius * cos(tau * i / 16), radius * sin(tau * i / 16))
                if best[0] <= SLACK:
                    break
            if best[0] > SLACK:
                visit(-radius, radius, -radius, radius)
        while queue and best[0] - queue[0][0] > gap - 2 * SLACK and nodes + 4 <= budget:
            _, lo, r, b, t = heappop(queue)
            u, v = (lo + r) / 2, (b + t) / 2
            for left, right in ((lo, u), (u, r)):
                for low, high in ((b, v), (v, t)):
                    visit(left, right, low, high)
        lower = min(best[0], queue[0][0]) if queue else best[0]
        value, _, x, y = best
        shift = self.world((x, y))
        norm = hypot(*shift)
        if norm > radius:
            shift = tuple(a * radius / norm for a in shift)
        found = self.fixed(shift)
        if abs(found - value) > 1e-8:
            raise ArithmeticError("changed optimum after coordinate transform")
        return dict(
            radius=radius,
            lower=max(0.0, lower - SLACK),
            upper=min(1.0, found + SLACK),
            value=found,
            shift=list(shift),
            tiles=nodes,
            probes=probes,
        )
