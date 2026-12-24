from dataclasses import replace
import math
import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from rover_dynamics.run import Rig
from rover_dynamics.scene import Scene, Patch
from . import physical as p


def test_projected_primitives():
    level = np.eye(3)[:2]
    lo, hi = p.projected(p.G.mjGEOM_BOX, [1.0, 1.0, 2.0], np.array([1.3, 1.4]), level)
    assert lo <= 0.5 <= hi
    for xy in ([0.0, 0.0], [0.0, 0.8]):
        assert (
            p.projected(p.G.mjGEOM_BOX, [1.0, 1.0, 1.0], np.array(xy), level)[0] == 0.0
        )
    x = np.array([0.3, 0.4])
    for kind in (p.G.mjGEOM_CAPSULE, p.G.mjGEOM_SPHERE):
        a, b = p.projected(kind, [0.25, 0.4], x, level)
        assert a == b == pytest.approx(0.25)
    tilted = level[:, [2, 1, 0]]
    a, b = p.projected(p.G.mjGEOM_CAPSULE, [0.25, 0.4], x, tilted)
    assert a == b == pytest.approx(0.15)
    with pytest.raises(ValueError):
        p.projected(p.G.mjGEOM_PLANE, [1.0, 1.0, 0.0], x, level)


def test_wheel_rim_approximation_on_analytic_cases():
    for t in np.linspace(-np.pi, np.pi, 127):
        x = np.array([math.cos(t), math.sin(t)])
        for axes, expected in [
            (np.eye(3)[:2], 0.86),
            (
                np.array([[0, 0, 1], [0, 1, 0]]),
                math.hypot(max(0, abs(x[0]) - 0.045), max(0, abs(x[1]) - 0.14)),
            ),
        ]:
            lo, hi = p.projected(p.G.mjGEOM_CYLINDER, [0.14, 0.045], x, axes)
            assert lo <= expected <= hi
            assert hi - lo < 5.0e-5


@pytest.mark.parametrize("wheel", ["sphere", "cylinder"])
def test_geometry_excludes_static_shapes_and_follows_the_articulation(wheel):
    s = Scene(wheel=wheel)
    r = Rig(s)
    q = r.data.qpos.copy()
    post = np.array([1.3, 0.12])
    frames = np.tile(q, (3, 1))
    frames[1, 0] += 0.14
    frames[2, 0] += 0.01
    g = p.measure(s, frames, post)
    assert g.minimum.tick == 1 and g.final.tick == 2
    assert g.minimum.hi_m + 0.09 < g.final.lo_m
    assert g.final.part == "tire_wheel_front_left"
    grounded = replace(s, patches=(Patch(*map(float, post), 0.12, 0.1, 0.1, 0.7),))
    assert p.measure(grounded, frames, post) == g
    # Monotone distance on the centerline alone is insufficient.
    center = p.measure(s, q[None], [1.3, 0.0])
    assert 0.78 < center.final.lo_m < 0.85
    assert center.final.hi_m > g.final.hi_m + 0.04
    assert center.minimum == center.final
    q[r.hinges[0]] += 0.25
    moved = p.measure(s, q[None], post)
    assert abs(moved.final.lo_m - g.final.lo_m) > 0.025


def test_invalid_scorer_inputs():
    q = Rig().data.qpos.copy()
    for frames, post in [
        (q[:16][None], [1.0, 0.0]),
        (q[None], [np.inf, 0.0]),
        (np.zeros((1, 17)), [1.0, 0.0]),
        (q[None], [13.0, 0.0]),
    ]:
        with pytest.raises(ValueError):
            p.measure(Scene(), frames, post)
