"""Checks that do not need a local physics archive or generated replay files."""

from __future__ import annotations

import numpy as np
import pytest
from rover_replay.records import canonical

from .shadow import Sight, area, hull, intersect, trim, blank, fraction, vertices
from .limit import rays
from .decode import compare


def box(center=(0, 0, 20), half=(9, 4, 8), angle=0.0):
    s, c = np.sin(angle), np.cos(angle)
    return dict(
        center=list(center),
        half=list(half),
        axes=[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
    )


CORNERS = np.array([[-18, 18, 0], [18, 18, 0], [18, -18, 0], [-18, -18, 0]], float)
EYE = np.array([20.0, 12.0, 300.0])
WHOLE = ((0.0, 0.0), (36.0, 0.0), (36.0, 36.0), (0.0, 36.0))


def test_degenerate_clips_are_empty():
    assert not hull([(0, 0), (1, 1), (1, 1), (2, 2)])
    uv = hull(WHOLE + ((3, 6), (0, 20)))
    assert uv == WHOLE
    assert not intersect(WHOLE, ((4, 4), (5, 5), (4, 4)))
    assert area(trim(uv, (10, 14, 8, 19))) == 44.0
    assert not trim(uv, (-30, -10, -10, 3))


def test_overlaps_and_white_holes_count_once():
    light = blank(49)
    assert len(light) == 5
    assert fraction([WHOLE] * 4, light) == 1
    left = trim(WHOLE, (0, 23, 0, 36))
    right = trim(WHOLE, (21, 36, 0, 36))
    assert fraction([left, right, left], light) == pytest.approx(1)
    assert fraction([trim(WHOLE, light[0])], light) == 0
    assert fraction([trim(WHOLE, (0, 6, 0, 6))], light) == pytest.approx(1 / 31)


def test_clips_the_box_above_the_table():
    assert vertices(box((0, 0, -9)), 0).shape == (0, 3)
    pts = vertices(box((0, 0, 2), angle=0.23), 0)
    assert len(pts) == 8
    assert np.sum(pts[:, 2] == 0) == 4
    m = Sight.build([box((0, 0, -4), (120, 120, 8))], EYE, CORNERS, 48)
    assert m.optimize(200)["lower"] > 0.999999


def test_analytic_planar_case():
    # The top face projects onto [0, 6] x [0, 6] of the print. Lower faces
    # project strictly inside it because the eye is directly above its center.
    s = Sight.build(
        [box(primary := (-15.0, 15.0, 5.0), (2.7, 2.7, 5.0))],
        [*primary[:2], 100.0],
        CORNERS,
        49,
    )
    assert s.fixed() == pytest.approx(1 / 31, abs=1e-12)
    assert s.fixed() == pytest.approx(s.optimize(0)["value"])


def test_zero_hidden_ink_never_needs_a_move():
    s = Sight.build([box((400, 200, 60))], EYE, CORNERS, 49)
    value = s.optimize(50)
    assert value["shift"] == [0, 0] and value["lower"] == 0
    assert s.fixed() == 0


def test_above_and_below_table_rays_agree():
    bodies = [
        box((-9, 3, 8), (7, 5, 12), 0.16),
        box((4, 6, 13), (5, 4, 2), -0.28),
        box((6, -4, 27), (4, 11, 6), 0.12),
    ]
    for h in (-0.13, 0.11):
        c = CORNERS + [0, 0, h]
        s = Sight.build(bodies, EYE, c, 48)
        for shift in [[40, -30], [0, 0], [-38, 116]]:
            n, total = rays(bodies, EYE, c, 48, shift, 64)
            assert s.fixed(shift) == pytest.approx(n / total, abs=0.0015)


def test_tiled_lower_estimate_checks_more_than_box_corners():
    rng = np.random.default_rng(824)
    for _ in range(12):
        bodies = [
            box(rng.uniform([-22, -22, -1], [22, 22, 28]), angle=rng.uniform(-0.5, 0.5))
            for _ in range(3)
        ]
        m = Sight.build(bodies, EYE, CORNERS, 49)
        bound = m._bound(-40, 7, -17, 46)
        for x, y in rng.uniform([-40, -17], [7, 46], size=(16, 2)):
            assert m._cost(x, y) >= bound - 1e-9


def test_tiled_bound_respects_circle_and_samples():
    bodies = [box((9, 3, 13), (5, 7, 6), 0.2), box((-12, 1, 4), (11, 6, 7), 0.07)]
    m = Sight.build(bodies, EYE, CORNERS, 48)
    initial = m.optimize(50, budget=1)
    best = m.optimize(50, gap=0.00015)
    assert best["lower"] >= initial["lower"] - 1e-9
    assert best["upper"] <= initial["upper"] + 1e-9
    assert best["upper"] - best["lower"] < 0.00015
    assert np.linalg.norm(best["shift"]) <= 50 + 1e-9
    assert best["value"] == m.fixed(best["shift"])
    assert best["upper"] < m.fixed() - 0.01
    for r in (0, 25, 50):
        for t in np.arange(64) * np.pi / 32:
            assert best["lower"] <= m.fixed([r * np.cos(t), r * np.sin(t)]) + 1e-9
    larger = m.optimize(200, seeds=[best["shift"]])
    assert larger["upper"] <= best["upper"] + 1e-9
    assert canonical(best) == canonical(m.optimize(50, gap=0.00015))


def test_world_axes_do_not_change_area():
    s = 0.58
    c = np.sqrt(1 - s * s)
    z = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    v = np.array([135.0, -213.0, 0.0])
    a = box((2, -3, 4), angle=-0.3)
    b = dict(a, center=z @ a["center"] + v, axes=z @ a["axes"])
    m = Sight.build([a], EYE, CORNERS, 48)
    n = Sight.build([b], z @ EYE + v, CORNERS @ z.T + v, 48)
    for move in [(0, 0), (150, -73), (42, 20)]:
        assert m.fixed(move) == pytest.approx(n.fixed(z[:2, :2] @ move), abs=1e-11)
    assert m.optimize(50)["lower"] == pytest.approx(n.optimize(50)["lower"], abs=1e-11)


@pytest.mark.parametrize(
    "edit",
    [
        dict(center=[0, 0, np.inf]),
        dict(half=[0, 2, 3]),
        dict(center=[2, 2, 300]),
        dict(axes=np.diag([1.0, 1.0, -1.0])),
        dict(axes=np.eye(3) * 1.5),
    ],
)
def test_bad_solid(edit):
    with pytest.raises(ValueError):
        Sight.build([dict(box(), **edit)], EYE, CORNERS, 49)


def test_bad_evidence():
    for malformed in (
        CORNERS * 1.01,
        CORNERS + np.eye(4, 3),
        CORNERS + np.nan,
        CORNERS[:3],
    ):
        with pytest.raises(ValueError):
            Sight.build([box()], EYE, malformed, 49)
    for code in [True, 32, 50, "49"]:
        with pytest.raises(ValueError):
            Sight.build([], EYE, CORNERS, code)
    with pytest.raises(ValueError):
        Sight.build([box()] * 5, EYE, CORNERS, 49)


@pytest.mark.parametrize(
    "params",
    [
        dict(radius=np.inf),
        dict(radius=-1),
        dict(radius=201),
        dict(radius=50, budget=True),
        dict(radius=0, budget=0),
        dict(radius=5, seeds=[[0, 10]]),
        dict(radius=5, gap=0),
        dict(radius=0, seeds=[[np.nan, 0]]),
    ],
)
def test_bad_budget(params):
    with pytest.raises(ValueError):
        Sight.build([box()], EYE, CORNERS, 49).optimize(**params)


def test_paired_transitions_include_losses():
    def example(index, a, b, c):
        return dict(
            index=index,
            hidden=[0.3, 0.2, 0.1],
            captures={
                "repeat": {"readable": a},
                "translated": {"readable": b},
                "least_ink_hidden": {"readable": c},
            },
        )

    r = compare(
        [
            example(8, True, False, False),
            example(9, False, True, True),
            example(10, True, True, False),
        ]
    )
    assert r["gains"] == dict(repeat=[9], translated=[])
    assert r["losses"] == dict(repeat=[8, 10], translated=[10])
    assert compare([])["mean"] is None
