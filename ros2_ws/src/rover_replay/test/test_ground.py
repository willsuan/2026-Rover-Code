from dataclasses import replace

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.geometry import Footprint, Pose
from rover_replay.ground import Cell, Mount, GroundView
from rover_replay.ground_trial import Scene, Step, capture, cast, directions, scenario
from rover_replay.guard import Coverage
from rover_replay.records import Profile
from rover_replay.wire import Frame, Kind, Source

M = Mount()
P = Profile.read()
B = Footprint()


def view():
    return GroundView(M, 1, P)


def data(kind="flat", seed=78433):
    return capture(M, scenario(seed, kind))


def test_rays_and_forward_convention():
    for m in (M, replace(M, pose=Pose(0.2, -0.1, 0.2), roll_rad=-0.175)):
        r = m.rotation()
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)
        actual = GroundView(m, 1, P)
        for got, truth in zip(actual.rays, directions(m)):
            np.testing.assert_allclose(got, truth, atol=3e-7)
    assert view().rays[1][0, -1] < 0
    assert view().rays[2][-1, 100] < 0
    with pytest.raises(ValueError):
        replace(M, height_m=0.0)


def test_true_plane_noisy_and_perfect():
    for slope, cross in [(0.0, 0.0), (0.1, 0.0), (-0.09, 0.06)]:
        s = Scene(127, slope, cross, None, dropout=0.0, noise_px=0.0, spikes=0.0)
        depth, (x, y, z) = cast(M, s)
        valid = np.isfinite(depth)
        np.testing.assert_allclose(z[valid], (x * slope + y * cross)[valid], atol=2e-6)
        patch = view().consume(1030, capture(M, s))
        np.testing.assert_allclose(patch.plane, (slope, cross, 0.0), atol=0.001)
        assert patch.forward(B) > 2
        assert not patch.grid.flags.writeable
        if slope:
            assert (
                GroundView(M, 1, P, adaptive=False)
                .consume(1030, capture(M, s))
                .forward(B)
                == 0.0
            )


@pytest.mark.parametrize("kind", ["rise", "curb", "drop", "trench", "gap"])
def test_partial_cell_cannot_extend_to_edge(kind):
    for seed in (78433, 78434, 78439):
        case = scenario(seed, kind)
        p = view().consume(1030, capture(M, case))
        step = case.feature or case.gap
        assert p.forward(B) <= step.start - B.front
        if kind == "rise":
            assert (p.grid == Cell.RISE).any()
        if kind == "drop":
            assert (p.grid == Cell.DROP).any()


def test_clock_reset_and_independent_ordering():
    s = view()
    f = data()
    t = replace(f, depth_stamp=Stamp(1, 1003, 1))
    s.consume(1030, t)
    with pytest.raises(ValueError, match="ground_repeat"):
        s.consume(1035, replace(t, seq=2, stamp=Stamp(1, 1002, 1)))
    with pytest.raises(ValueError, match="ground_reset"):
        s.consume(1040, replace(t, seq=3, depth_stamp=Stamp(1, 1002, 1)))
    with pytest.raises(ValueError, match="ground_reset"):
        s.consume(
            1050, replace(f, seq=4, stamp=Stamp(1, 1040), depth_stamp=Stamp(1, 1041))
        )


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(calibration="stale"), "ground_calibration"),
        (dict(camera=replace(M.camera, fx=401.0)), "ground_calibration"),
        (dict(depth=np.zeros((1, 2), np.float32)), "ground_depth"),
        (dict(depth_stamp=Stamp(2, 1001)), "ground_reset"),
        (dict(depth_stamp=Stamp(1, 1009, 1)), "ground_timing"),
        (dict(stamp=Stamp(1, 1031)), "ground_timing"),
    ],
)
def test_bad_capture(change, reason):
    with pytest.raises(ValueError, match=reason):
        view().consume(1030, replace(data(), **change))


def test_stamp_and_sweep_can_only_be_restricted():
    other = Coverage(Stamp(1, 1015, 2), 0.8, 0.9, 2.4, 0.32, 0.13)
    p = view().consume(1030, data("rise"))
    c = p.tighten(other, 1040, 1, P)
    assert c.forward_m <= other.forward_m and c.rear_m == other.rear_m
    assert c.sweep_m < other.sweep_m
    assert c.stamp == Stamp(1, 1000, 2)
    assert c.speed_mps == other.speed_mps and c.turn_radps == other.turn_radps
    with pytest.raises(ValueError, match="coverage_required"):
        p.tighten(None, 1040, 1, P)
    with pytest.raises(ValueError, match="coverage_age"):
        p.tighten(other, 1098, 1, P)
    with pytest.raises(ValueError, match="ground_timing"):
        view().consume(1099, data())


@pytest.mark.parametrize("kind", ["blank", "excess"])
def test_unobserved_reference_blocks(kind):
    p = view().consume(1030, data(kind))
    assert p.plane is None and p.forward(B) == 0.0
    with pytest.raises(ValueError, match="no_ground_reference"):
        p.tighten(Coverage(Stamp(1, 1000), 1.0, 2.0, 3.0, 0.0, 0.0), 1030, 1, P)


def test_disagreement_denies_request_even_with_clear_planar_scan():
    step = Step(0.94, 1.7, -0.25, 0.25, -0.24)
    f = capture(M, Scene(8154, 0.0, 0.0, step))
    p = view().consume(1030, f)
    intent = Frame(Kind.DRIVE, 311, 3, 1, 2, 1010, 120, Source.NAV, 800, 0)
    other = Coverage(Stamp(1, 1017), 4.0, 3.0, 2.4, 0.6, 0.0)
    assert other.check(1035, 1, P, intent) > 1035
    with pytest.raises(ValueError, match="clearance"):
        p.tighten(other, 1035, 1, P).check(1035, 1, P, intent)
