import cv2
import numpy as np
import pytest

from . import lean as L, scene as C, imu as I, optical as O
from .test_fusion import panel


def test_masks_leave_measurements_intact():
    p = panel()
    raw = p.measurements["images"].copy()
    for name in L.ALL:
        v = L.narrow(p, name).view("none")
        for i in range(4):
            z = v.images[..., i, :]
            if i in L.retained(name):
                np.testing.assert_array_equal(raw[..., i, :], z)
            else:
                assert not z.any()
        assert not np.shares_memory(v.images, p.measurements["images"])
    np.testing.assert_array_equal(p.measurements["images"], raw)
    with pytest.raises(ValueError):
        L.mask(raw, "all")
    with pytest.raises(ValueError):
        L.mask(raw[..., :2, :], "gyro")


def test_reduced_raw_pipeline(monkeypatch):
    cv2.setNumThreads(1)
    case = C.draw(33, "gap", 6)
    x, _ = C.acquire(case)
    expected, _ = C.reduce(x)

    def forbidden(*args, **kwargs):
        pytest.fail("excluded solver called")

    monkeypatch.setattr(L.M, "solve", forbidden)
    for name in ("paired", "gyro"):
        if name == "gyro":
            monkeypatch.setattr(L.P, "refine", forbidden)
        attitude = I.Attitude(x.start_up)
        reader = L.Reduced(C.MOUNT, name)
        reader.start(x.frames[0])
        for j in range(C.COUNT):
            delta = attitude.advance(x.gyro[j * 5 : j * 5 + 6])
            result = reader.observe(j + 1, x.frames[j + 1], delta)
            np.testing.assert_array_equal(
                result.solutions, L.mask(expected["images"][j], name)
            )
            np.testing.assert_array_equal(result.quality, expected["quality"][j])
            assert len(result.refusals) == len(O.SOLVERS)
            for i in set(range(4)) - set(L.retained(name)):
                assert result.refusals[i] == "excluded"
