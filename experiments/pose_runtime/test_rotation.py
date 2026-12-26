import cv2 as cv
import numpy as np
import pytest

from optical_release import pose as P, detector as D
from table_witness import fixture as F
from rover_replay.records import canonical

from . import rotation as U, reader as R


@pytest.fixture(scope="module")
def bank():
    cv.setNumThreads(1)
    return U.Bank.build(True)


def test_integral_prefix_bounds():
    w, h = U.PREFIX
    assert 291 < w < P.SIDE and 215 < h < P.SIDE
    for x0, y0, x1, y1, _ in P.TEMPLATE:
        assert P.MID + 0.5 + min(x0, y0) / P.RES - P.HALF > 1
        assert P.MID + 0.5 + x1 / P.RES + P.HALF < w - 1
        assert P.MID + 0.5 + y1 / P.RES + P.HALF < h - 1


def test_every_fine_and_coarse_angle_keeps_exact_scores(bank):
    signal = (
        np.random.default_rng(45642).uniform(-1, 1, (P.SIDE, P.SIDE)).astype(np.float32)
    )
    coarse = bank.coarse(signal)
    assert len(bank.maps) == len(P.ANGLES)
    for i, angle in enumerate(P.ANGLES):
        actual = P.evaluate(signal, angle)
        assert coarse[i].tobytes() == actual.tobytes()
        for q in angle + P.FINE:
            prefix = U.integral_score(U.rotate(signal, U.transform(q)))
            assert prefix.tobytes() == P.evaluate(signal, q).tobytes()


def test_cached_planes_preserve_interpolation_at_every_boundary(bank):
    signal = np.zeros((P.SIDE, P.SIDE), np.float32)
    signal[::2, ::2] = 1.0
    signal[0] = -0.5
    signal[:, -1] = 0.25
    signal[-1, :] = -1.0
    for entry, m in zip(bank.maps, bank.transforms, strict=True):
        expected = cv.warpAffine(signal, m, (P.SIDE, P.SIDE), flags=U.FLAGS)
        prefix = expected[: U.PREFIX[1], : U.PREFIX[0]]
        assert U.rotate(signal, m).tobytes() == prefix.tobytes()
        if entry is not None:
            assert entry.remap(signal).tobytes() == prefix.tobytes()
            assert (
                not entry.cells.flags.writeable and not entry.fractions.flags.writeable
            )


def test_bad_map_is_never_enabled():
    rng = np.random.default_rng(56845)
    probe = rng.standard_normal((P.SIDE, P.SIDE), dtype=np.float32)
    fake = np.zeros((P.SIDE, P.SIDE, 3), np.float32)
    assert U.prepare(U.transform(0.0), fake, probe) is None


def test_no_signal_and_malformed_inputs(bank):
    empty = np.zeros((P.SIDE, P.SIDE), np.float32)
    assert R.search(P.Map(empty, empty, np.empty((0, 3))), bank) is None
    with pytest.raises(ValueError):
        R.search(P.Map(np.ones_like(empty), empty, np.empty((0, 3))), bank)
    cameras = F.surveyed()
    fake = np.ones((2, 5, 160, 160), np.float32)
    with pytest.raises(ValueError):
        R.measure(cameras, fake, bank)


def test_randomized_maps_and_unsupported_peaks(bank):
    rng = np.random.default_rng(42682)
    full = np.ones((P.SIDE, P.SIDE), np.float32)
    signal = rng.uniform(-1, 1, full.shape).astype(np.float32)
    grid = P.Map(signal, full, np.empty((0, 3)))
    assert canonical(R.solve(grid, bank)) == canonical(D.solve(grid))
    assert canonical(R.solve(grid, U.Bank.build(False))) == canonical(D.solve(grid))


def test_cannot_confirm_reused_depth_with_a_new_calibration(bank):
    cameras = F.surveyed()
    rng = np.random.default_rng(829952)
    side = rng.uniform(0.4, 0.7, (5, 160, 160)).astype(np.float32)
    with pytest.raises(ValueError):
        R.measure(cameras, np.stack((side, side)), bank)
