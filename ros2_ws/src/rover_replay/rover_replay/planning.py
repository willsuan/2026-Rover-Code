"""Offline ENU elevation planning. Rows increase north, columns east."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .records import finite

Cell = tuple[int, int]
Point = tuple[float, float]
SQRT2 = math.sqrt(2.0)
MOVES = tuple(
    (i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j
)


@dataclass(frozen=True, slots=True)
class Plan:
    points: tuple[Point, ...]
    length_m: float
    above_10_deg_m: float
    cost: float
    expanded: int


class Terrain:
    """Build a shared hard exclusion raster before applying path preferences."""

    def __init__(
        self,
        elevation: np.ndarray,
        blocked: np.ndarray,
        resolution: float,
        origin: Point,
        inflation_m: float,
        *,
        grade_limit_deg: float = 18.0,
    ):
        raw = np.asarray(elevation, dtype=float)
        blocked = np.asarray(blocked)
        if (
            raw.ndim != 2
            or min(raw.shape) < 3
            or raw.shape != blocked.shape
            or blocked.dtype != np.bool_
            or len(origin) != 2
            or not finite(resolution, inflation_m, *origin, grade_limit_deg)
            or resolution <= 0
            or inflation_m < 0
            or not 0 < grade_limit_deg < 90
        ):
            raise ValueError("invalid terrain")
        self.elevation = raw.copy()
        self.exclusions = blocked.copy()
        self.elevation.flags.writeable = False
        self.exclusions.flags.writeable = False
        self.inflation_m = inflation_m
        self.grade_limit_deg = grade_limit_deg
        self.resolution = resolution
        self.origin = tuple(origin)
        self.slope = np.degrees(np.arctan(np.hypot(*np.gradient(raw, resolution))))
        invalid = (
            blocked
            | ~np.isfinite(raw)
            | ~np.isfinite(self.slope)
            | (self.slope > grade_limit_deg)
        )
        free = np.pad((~invalid).astype(np.uint8), 1)
        distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
            1:-1, 1:-1
        ]
        # Shrink free space by the maximum combined half-diagonals of the
        # unknown and traversed cells, including sub-cell tracking positions.
        self.clearance = distance.astype(float) * resolution - resolution * SQRT2
        self.blocked = self.clearance <= inflation_m + 1e-7
        for a in (self.blocked, self.slope, self.clearance):
            a.flags.writeable = False

    def cell(self, point: Point) -> Cell:
        if len(point) != 2 or not finite(*point):
            raise ValueError("invalid coordinates")
        x, y = (
            math.floor((a - b) / self.resolution + 0.5)
            for a, b in zip(point, self.origin)
        )
        if not (0 <= x < self.blocked.shape[1] and 0 <= y < self.blocked.shape[0]):
            raise ValueError("off_map")
        return y, x

    def point(self, cell: Cell) -> Point:
        i, j = cell
        return self.origin[0] + j * self.resolution, self.origin[
            1
        ] + i * self.resolution

    def weights(
        self, slope_weight: float, margin_m: float, reserve_weight: float = 0.0
    ) -> np.ndarray:
        if (
            not finite(slope_weight, margin_m, reserve_weight)
            or not 0 <= reserve_weight <= 50
            or not 0 <= slope_weight <= 50
            or margin_m < 0
        ):
            raise ValueError("invalid costs")
        weight = 1 + slope_weight * (self.slope / 10.0) ** 2
        if margin_m > 0:
            weight += 3 * np.maximum(0.0, 1 - self.clearance / margin_m) ** 2
        if reserve_weight:
            # Separate the blocked set from a soft buffer for later scan
            # returns, corner cutting and small map corrections.
            reserve = self.inflation_m + 0.45
            weight += (
                reserve_weight * np.maximum(0.0, (reserve - self.clearance) / 0.4) ** 2
            )
        weight[self.blocked] = np.inf
        return weight

    def solve(
        self,
        start: Point,
        goal: Point,
        *,
        slope_weight: float = 1.0,
        margin_m: float = 0.0,
        backend: str = "auto",
        reserve_weight: float = 0.0,
    ) -> Plan:
        if backend not in ("auto", "python", "native"):
            raise ValueError("unknown solver")
        root, target = self.cell(start), self.cell(goal)
        if self.blocked[root] or self.blocked[target]:
            raise ValueError("blocked_endpoint")
        costs = self.weights(slope_weight, margin_m, reserve_weight)
        if root == target:
            length = math.dist(start, goal)
            return Plan(
                (tuple(start), tuple(goal)) if length > 0 else (tuple(start),),
                length,
                length if self.slope[root] > 10 else 0.0,
                length * float(costs[root]),
                1,
            )
        if backend != "python":
            try:
                from _rover_astar import solve
            except ModuleNotFoundError as exc:
                if exc.name != "_rover_astar" or backend == "native":
                    raise
            else:
                path, d, expanded = solve(costs, root, target)
                return self._plan(start, goal, path, d, expanded, costs)
        width = self.blocked.shape[1]
        flat = costs.ravel().tolist()
        ti, tj = target
        origin = root[0] * width + root[1]
        dest = ti * width + tj
        moves = tuple(
            (di * width + dj, di * width, dj, step * 0.5) for di, dj, step in MOVES
        )
        queue = [(0.0, 0.0, origin)]
        parents = {origin: None}
        best = {origin: 0.0}
        expanded = 0
        # All boundary cells are blocked. A diagonal requires both axial
        # neighbours free, so flat indices never wrap into another row.
        while queue:
            _, d, cell = heapq.heappop(queue)
            if d > best[cell]:
                continue
            expanded += 1
            if cell == dest:
                path = []
                while cell is not None:
                    path.append(divmod(cell, width))
                    cell = parents[cell]
                path.reverse()
                return self._plan(start, goal, path, d, expanded, costs)
            for delta, di, dj, half in moves:
                n = cell + delta
                if flat[n] == math.inf or (
                    di
                    and dj
                    and (flat[cell + di] == math.inf or flat[cell + dj] == math.inf)
                ):
                    continue
                score = d + (flat[cell] + flat[n]) * half
                if score + 1e-10 >= best.get(n, math.inf):
                    continue
                parents[n] = cell
                best[n] = score
                i, j = divmod(n, width)
                a, b = abs(i - ti), abs(j - tj)
                estimate = max(a, b) + (SQRT2 - 1) * min(a, b)
                heapq.heappush(queue, (score + estimate, score, n))
        raise ValueError("no_route")

    def _plan(self, start, goal, path, cost, expanded, costs):
        centers = [self.point(c) for c in path]
        points = [tuple(start)]
        for p in [*centers, tuple(goal)]:
            if math.dist(points[-1], p) > 1e-9:
                points.append(p)
        length = exposed = 0.0
        for a, b in zip(points, points[1:]):
            segment = math.dist(a, b)
            length += segment
            if (self.slope[self.cell(a)] + self.slope[self.cell(b)]) * 0.5 > 10:
                exposed += segment
        cost = (
            cost * self.resolution
            + math.dist(start, centers[0]) * costs[path[0]]
            + math.dist(goal, centers[-1]) * costs[path[-1]]
        )
        return Plan(tuple(points), length, exposed, float(cost), expanded)

    def free_segment(self, start: Point, end: Point) -> bool:
        """Conservative supercover of a line, including exact corner ties."""
        try:
            i, j = self.cell(start)
            ti, tj = self.cell(end)
        except ValueError:
            return False
        if self.blocked[i, j] or self.blocked[ti, tj]:
            return False
        dx, dy = end[0] - start[0], end[1] - start[1]
        sx = 1 if dx > 0 else -1
        sy = 1 if dy > 0 else -1
        cx, cy = self.point((i, j))
        step = self.resolution
        tx = (cx + sx * step / 2 - start[0]) / dx if dx else math.inf
        ty = (cy + sy * step / 2 - start[1]) / dy if dy else math.inf
        while (i, j) != (ti, tj):
            if i != ti and j != tj and abs(tx - ty) < 1e-10:
                if self.blocked[i + sy, j] or self.blocked[i, j + sx]:
                    return False
                i += sy
                j += sx
                tx += step / abs(dx)
                ty += step / abs(dy)
            elif i == ti or (j != tj and tx < ty):
                j += sx
                tx += step / abs(dx)
            else:
                i += sy
                ty += step / abs(dy)
            if self.blocked[i, j]:
                return False
        return True
