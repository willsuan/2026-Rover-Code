import heapq
import math
from dataclasses import replace

import numpy as np
import pytest

from rover_replay.geometry import Pose
from rover_replay.navigation import Navigator, fixture_graph
from rover_replay.planning import Terrain


def dijkstra(grid, costs, start, goal):
    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        current, cell = heapq.heappop(heap)
        if cell == goal:
            return current
        if current > dist[cell]:
            continue
        i, j = cell
        for a in range(i - 1, i + 2):
            for b in range(j - 1, j + 2):
                if grid.blocked[a, b] or grid.blocked[i, b] or grid.blocked[a, j]:
                    continue
                d = (
                    current
                    + math.hypot(i - a, j - b)
                    * (costs[i, j] + costs[a, b])
                    * 0.5
                    * grid.resolution
                )
                if d < dist.get((a, b), math.inf):
                    dist[(a, b)] = d
                    heapq.heappush(heap, (d, (a, b)))
    return math.inf


def test_against_dijkstra():
    rng = np.random.default_rng(238)
    good = 0
    for k in range(40):
        z = rng.normal(0, 0.02, (25, 25))
        block = rng.random(z.shape) < 0.035
        block[:6, :6] = False
        block[18:, 18:] = False
        grid = Terrain(z, block, 0.5, (1.0, -4.0), 0.1)
        a, b = (3, 3), (21, 21)
        cost = dijkstra(grid, grid.weights(float(k % 3), 0.0), a, b)
        if math.isinf(cost):
            with pytest.raises(ValueError):
                grid.solve(grid.point(a), grid.point(b))
            continue
        good += 1
        p = grid.solve(grid.point(a), grid.point(b), slope_weight=float(k % 3))
        assert p.cost == pytest.approx(cost)
        assert all(grid.free_segment(x, y) for x, y in zip(p.points, p.points[1:]))
    assert good >= 20


def test_no_corner_cutting_or_unknown():
    z = np.zeros((12, 12))
    block = np.zeros_like(z, bool)
    block[5, 8] = True
    block[8, 5] = True
    grid = Terrain(z, block, 1.0, (0.0, 0.0), 0.0)
    assert not grid.free_segment((6.0, 6.0), (7.0, 7.0))
    assert not grid.free_segment((7.0, 7.0), (6.0, 6.0))
    assert not grid.free_segment((-2.0, 1.0), (7.0, 7.0))
    assert grid.solve((6.0, 6.0), (7.0, 7.0)).length_m > math.sqrt(2)
    z[5, :] = np.nan
    grid = Terrain(z, block, 1.0, (0.0, 0.0), 0.0)
    assert not grid.free_segment((4.0, 2.0), (4.0, 9.0))
    with pytest.raises(ValueError):
        grid.solve((4.0, 2.0), (4.0, 9.0))


def flat():
    return Terrain(
        np.zeros((91, 101)), np.zeros((91, 101), bool), 0.1, (0.0, 0.0), 0.81
    )


def test_start_cancel_and_lifecycle():
    graph = fixture_graph()
    pose = Pose(2.0, 2.0, 0.0)
    for _ in range(20):
        nav = Navigator(flat())
        nav.start(0, "g", pose, (7.0, 5.0), graph)
        assert nav.update(1, pose, graph, "ok").speed > 0
        assert not nav.cancel("wrong")
        assert nav.cancel("g")
        assert nav.update(2, pose, graph, "ok").speed == 0
        with pytest.raises(ValueError):
            nav.start(3, "g", pose, (7.0, 5.0), graph)
    for key, value in [
        ("active", graph.active[:-1]),
        ("clock", "wall"),
        ("datum", "unknown"),
        ("transforms", graph.transforms + (graph.transforms[0],)),
        ("transforms", graph.transforms[1:]),
        ("coverage", False),
        ("parked_aircraft", False),
    ]:
        bad = replace(graph, **{key: value})
        nav = Navigator(flat())
        with pytest.raises(ValueError):
            nav.start(0, "g", pose, (7.0, 5.0), bad)
        nav.start(0, "g", pose, (7.0, 5.0), graph)
        assert nav.update(1, pose, bad, "ok").speed == 0
        assert nav.goal is None


def test_continuous_tracking_and_goal_expires():
    nav = Navigator(flat())
    graph = fixture_graph()
    p = Pose(2.0, 2.0, -2.0)
    nav.start(0, "first", p, (7.0, 5.0), graph, final_yaw=-1.0)
    for t in range(0, 30000, 20):
        out = nav.update(t, p, graph, "ok")
        p = p.integrate(out.speed, out.yaw_rate, 0.02)
        if not nav.goal:
            break
    assert nav.status == "staged"
    assert math.hypot(p.x - 7, p.y - 5) < 0.15
    assert abs(p.yaw + 1.0) < 0.04
    nav.start(30000, "second", p, (4.0, 5.0), graph, timeout_ms=100)
    assert nav.update(30100, p, graph, "ok").state == "deadline"
    nav.start(31000, "third", p, (4.0, 5.0), graph)
    assert nav.update(31001, p, graph, "uncertainty").state == "localization"


def test_same_cell_path_and_unreachable():
    g = flat()
    p = (2.01, 2.03)
    assert g.solve(p, p).length_m == 0.0
    assert g.solve(p, (2.02, 2.04)).length_m == pytest.approx(math.sqrt(0.0002))
    with pytest.raises(ValueError):
        g.solve((0.0, 0.0), p)
    with pytest.raises(ValueError):
        g.solve((float("nan"), 1.0), p)


def test_native_if_built():
    _rover_astar = pytest.importorskip("_rover_astar")
    for bad in [
        np.zeros((5, 5)),
        np.ones((5, 5)),
        np.zeros(2),
        np.full((6, 6), np.nan),
    ]:
        with pytest.raises(ValueError):
            _rover_astar.solve(bad, (1, 1), (3, 3))
    rng = np.random.default_rng(38719)
    for _ in range(160):
        z = rng.normal(0, 0.01, (40, 45))
        blocked = rng.random(z.shape) < 0.028
        grid = Terrain(z, blocked, 0.3, (-2.0, -2.0), 0.16)
        outputs = []
        for backend in ("native", "python"):
            try:
                outputs.append(grid.solve((-0.5, -0.5), (9.0, 8.0), backend=backend))
            except ValueError as exc:
                outputs.append(str(exc))
        assert outputs[0] == outputs[1]
