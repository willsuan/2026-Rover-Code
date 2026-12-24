from dataclasses import replace

import numpy as np
import pytest

from .episodes import LAYOUT, HISTORY, END, TICKS
from .observations import inputs, targets, relative, join, Query


def rows(n):
    a = {k: np.zeros((n, *shape), dtype="f4") for k, shape in LAYOUT.items()}
    a["rates"][:, :, 1] = np.arange(TICKS + 1) / 50
    a["twist"][:, :, 2] = -np.arange(TICKS + 1) / 50
    a["commands"][:, :, 0] = np.arange(TICKS) // 5 / 50
    a["pose"][:, :, 0] = np.arange(TICKS + 1) / 100
    a["normal"][:] = 60.0
    return a


def test_alignment_and_tail_contract():
    a = rows(3)
    x = inputs(a)
    assert x.history.encoder.shape == (3, 20, 6)
    np.testing.assert_array_equal(x.history.encoder[:, -1], a["rates"][:, 100])
    np.testing.assert_array_equal(x.history.gyro[:, 0], a["twist"][:, 5, 2])
    assert x.plan.shape == (3, 30, 2)
    assert inputs(a, tail=False).plan.shape == (3, 20, 2)
    np.testing.assert_array_equal(x.plan[:, 0], a["commands"][:, 100])
    np.testing.assert_array_equal(x.history.actions[:, -1], a["commands"][:, 99])
    a["normal"][0, 100] = 0
    a["normal"][1, 101] = 0
    a["belly"][2, 105] = 1
    y = targets(a)
    assert y.path.shape == (3, 30, 3)
    np.testing.assert_allclose(y.path[0, :, 0], np.arange(1, 31) * 0.05, atol=2e-7)
    assert y.low_load[:, 0].tolist() == [False, True, False]
    assert y.contact[:, 0].tolist() == [False, False, True]


def test_only_measurements_before_cut_and_planned_commands():
    a = rows(1)
    expected = inputs(a)
    restricted = {k: a[k] for k in ("commands", "rates", "twist")}
    for k in ("rates", "twist"):
        restricted[k][:, HISTORY + 1 :] = np.nan
    restricted["twist"][:, :, :2] = np.nan
    actual = inputs(restricted)
    for field in ("encoder", "actions", "gyro"):
        np.testing.assert_array_equal(
            getattr(actual.history, field), getattr(expected.history, field)
        )
    np.testing.assert_array_equal(actual.plan, expected.plan)
    a["commands"][:, END + 2] = 0.55
    with pytest.raises(ValueError, match="100 ms"):
        inputs(a)
    assert inputs(a, tail=False).plan.shape[1] == 20


def test_join_reflect_and_validate():
    a = rows(2)
    src = inputs(a)
    copied = src.mirrored().mirrored()
    assert np.array_equal(src.history.encoder, copied.history.encoder)
    assert np.array_equal(src.history.gyro, copied.history.gyro)
    assert np.array_equal(src.plan, copied.plan)
    x, y = join([(src, targets(a)), (copied, targets(a))])
    assert x.plan.shape[0] == y.path.shape[0] == 4
    assert x.take([2]).plan.shape == (1, 30, 2)
    with pytest.raises(ValueError):
        Query(x.history, x.plan[:, :0]).validate()
    with pytest.raises(ValueError):
        replace(src, history=replace(src.history, gyro=np.ones((3, 20)))).validate()
    with pytest.raises(ValueError):
        join([])


def test_local_frame_respects_origin_and_keeps_unwrapped_yaw():
    origin = np.array([[3, -1, np.pi / 2]])
    path = np.array([[[4.0, -1, 5 * np.pi / 2], [3.0, -0.5, 0]]])
    a = relative(path, origin)
    np.testing.assert_allclose(
        a[0], [[0, -1, 2 * np.pi], [0.5, 0, -np.pi / 2]], atol=1e-14
    )
