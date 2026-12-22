import io
import math
import random
from dataclasses import replace

import numpy as np
import pytest

from rover_replay.broker import Batch, MockBus, Port
from rover_replay.cli import main
from rover_replay.drive import Geometry, Plant, Response, channels, wheel_sides
from rover_replay.geometry import Footprint, Pose
from rover_replay.identification import COLUMNS, fixture, identify, load_trace


def test_mixed_clients():
    ports = tuple(Port("a", i, "drive" if i < 4 else "arm", 50) for i in range(8))
    bus = MockBus(ports)
    rng = random.Random(13579)
    for owner in ("drive", "arm"):
        bus.arm(0, owner, 1)
    last = [0.0, 0.0]
    for i in range(1000):
        k = i % 2
        value = rng.uniform(-1, 1)
        owner = ("drive", "arm")[k]
        b = Batch(
            owner,
            1,
            i + 1,
            1 + i * 5,
            1 + i * 5 + 40,
            tuple(("a", j + 4 * k, value) for j in range(4)),
        )
        bus.submit(1 + i * 5, b)
        last[k] = value
        assert bus.read(1 + i * 5) == {("a", j): last[j // 4] for j in range(8)}
    assert bus.read(5031) == {("a", j): 0.0 if j < 4 else last[1] for j in range(8)}
    assert not any(bus.read(5036).values())


def test_broker_conflict_and_no_partial_commit():
    with pytest.raises(ValueError):
        MockBus((Port("a", 1, "x", 50), Port("a", 2, "y", 60)))
    with pytest.raises(ValueError):
        MockBus((Port("a", 1, "x", 50), Port("a", 1, "y", 50)))
    bus = MockBus((Port("a", 1, "x", 50), Port("a", 2, "y", 50)))
    bus.arm(0, "x", 3)
    bus.arm(0, "y", 4)
    x = Batch("x", 3, 1, 1, 41, (("a", 1, 0.4),))
    y = Batch("y", 4, 1, 1, 41, (("a", 2, 0.7),))
    bus.submit(1, x)
    bus.submit(1, y)
    with pytest.raises(ValueError):
        bus.submit(
            2,
            replace(
                x, issued_ms=2, sequence=2, demands=(("a", 1, 0.9), ("a", 2, -1.0))
            ),
        )
    assert bus.read(2) == {("a", 1): 0.0, ("a", 2): 0.7}
    with pytest.raises(ValueError):
        bus.arm(3, "x", 3)
    bus.fail()
    assert not any(bus.read(4).values())
    with pytest.raises(ValueError):
        bus.arm(4, "x", 4)


def test_group_signs_and_curvature():
    assert channels(0.1, -0.4, (1, -1, -1, 1)) == (0.1, -0.1, 0.4, -0.4)
    with pytest.raises(ValueError):
        channels(0.1, 0.2, (1, 1, 1, 0))
    geom = Geometry()
    for v, w in [(0.2, -0.4), (-0.5, 0.6), (0.0, 0.4)]:
        a, b = geom.sides(v, w)
        assert geom.twist(a / 0.14, b / 0.14) == pytest.approx((v, w))
    a, b = geom.sides(1.0, 1.0, 0.7)
    v, w = geom.twist(a / 0.14, b / 0.14)
    assert b == pytest.approx(0.7) and w / v == pytest.approx(1.0)
    assert wheel_sides((1, 1.2, 5, -1, -1, -1.1)) == pytest.approx((1.1, -3.1 / 3))
    for invalid in [(0.0, 1.0, 2.0), (0.0, 0.7, 1.21), (1.0, 2.0, float("nan"))]:
        with pytest.raises(ValueError):
            wheel_sides((*invalid, 0, 0, 0))


def test_stop_drops_pending_command_without_instant_rest():
    g = Plant(Pose(0, 0, 0), left=Response(1, 0.10), right=Response(1, 0.10))
    g.step(1, 1, enabled=True)
    assert g.v == 0
    g.step(1, 1, enabled=True)
    before = g.v
    g.step(1, 1, enabled=False)
    assert 0 < g.v < before
    v = g.v
    g.step(0, 0, enabled=True)
    assert 0 < g.v < v


def test_geometry_and_nearest_point():
    a = Pose(0.5, -1.0, math.pi / 2)
    b = a.integrate(0.5, 0.1, 0.5)
    assert a.local(*a.point(2.2, -0.1)) == pytest.approx((2.2, -0.1))
    assert a.compose(a.relative(b)).x == pytest.approx(b.x)
    body = Footprint()
    assert body.clearance(a, a.point(1.0, 0.0), 0.05) == pytest.approx(0.35)
    assert body.clearance(a, a.point(-1.0, 0.0), 0.05) == pytest.approx(0.33)
    assert body.clearance(a, a.point(0.9, 0.91), 0.05) == pytest.approx(0.45)
    assert body.clearance(a, a.point(0.0, 0.0)) < 0


@pytest.mark.parametrize("seed", [12, 781, 788, 9001])
def test_identify_heldout(seed):
    fit = identify(fixture(seed))
    assert fit.train_rows == 900 and fit.holdout_rows == 450
    assert fit.left.delay_ticks == 2 and fit.right.delay_ticks == 3
    assert fit.left.tau_s == pytest.approx(0.12, abs=0.003)
    assert fit.right.tau_s == pytest.approx(0.16, abs=0.003)
    assert fit.geometry.track_m == pytest.approx(1.067, abs=0.004)
    assert fit.geometry.left_m == pytest.approx(0.13, abs=0.001)
    assert fit.speed_p95_mps < fit.nominal_speed_p95_mps / 2
    assert fit.turn_p95_radps < fit.nominal_turn_p95_radps / 5
    assert fit.response_p95_mps < 0.004


def data(x):
    b = io.StringIO()
    np.savetxt(b, x, delimiter=",", header=",".join(COLUMNS), comments="")
    return b.getvalue().encode()


def test_missing_excitation_and_gaps():
    x = load_trace(fixture())
    for change in ["gap", "one_way", "sign", "invert", "straight", "nonfinite"]:
        v = x.copy()
        if change == "gap":
            v[10, 0] += 1
        if change == "one_way":
            v[:, 2] = np.abs(v[:, 2])
        if change == "sign":
            v[:, 3] *= -1
        if change == "invert":
            v[:, 10] *= -1
        if change == "straight":
            v[:, 6:9] = v[:, 3:6]
        if change == "nonfinite":
            v[-1, 3] = np.nan
        with pytest.raises(ValueError):
            identify(data(v))


def test_fit_csv(tmp_path):
    path = str(tmp_path / "drive.csv")
    assert main(["fit-drive", "--fixture", path]) == 0
    assert main(["fit-drive", "--csv", path]) == 0
