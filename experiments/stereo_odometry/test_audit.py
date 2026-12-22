from dataclasses import replace
import copy
import numpy as np
import pytest

from stereo_quality.data import Images
from .audit import score, digest, reference
from .devon import parse_time, decode, CAMERA
from .motion import transform
from .pipeline import estimate


def step(i, ok=True):
    measurement = (
        dict(
            accepted=True,
            solve_ns=20,
            transform=transform(np.eye(3), [0.0, 0.0, 1.0]).tolist(),
        )
        if ok
        else dict(accepted=False, reason="lost", solve_ns=5)
    )
    return dict(
        first=i,
        second=i + 1,
        matching_ns=20,
        tracks=70,
        delta_us=80000,
        methods={"a": measurement},
    )


def test_relative_to_start_no_fitting_or_scale():
    rows = [step(i) for i in range(10)]
    rot = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    gps = np.column_stack((np.arange(11), np.zeros((11, 2))))
    a = score(rows, rot, gps, "a")
    assert a["end_error_m"] == 0 and a["continuous"]
    assert a["windows"]["5"]["measured"] == 6
    assert a["windows"]["10"]["chord_error_m"]["max"] == 0
    assert score(rows, rot, 2 * gps, "a")["end_error_m"] == 10.0
    rows[5] = step(5, False)
    b = score(rows, rot, gps, "a")
    assert b["end_error_m"] is None and not b["continuous"]
    assert b["prefix_pairs"] == 6 and b["prefix_m"] == 5.0
    assert b["windows"]["5"]["measured"] == 1 and b["windows"]["5"]["possible"] == 6
    assert b["rejected"] == {"lost": 1} and b["accepted"] == 9
    rows[0]["methods"]["a"]["transform"][3][3] = 0.0
    with pytest.raises(ValueError):
        score(rows, rot, gps, "a")


def test_decisions_exclude_timings_only():
    rows = [step(1), step(2, False)]
    second = copy.deepcopy(rows)
    second[0]["matching_ns"] += 2000
    second[1]["methods"]["a"]["solve_ns"] += 1200
    assert digest(rows) == digest(second)
    second[0]["methods"]["a"]["transform"][1][3] = 0.18
    assert digest(rows) != digest(second)


def test_time_and_bad_inputs():
    assert parse_time("2008-07-12T09:59:41.812500-05:00") == parse_time(
        "2008-07-12T14:59:41.812500+00:00"
    )
    with pytest.raises(ValueError, match="timestamp_zone"):
        parse_time("2008-07-12T14:59:41")
    with pytest.raises(ValueError):
        decode(b"wrong")
    raw = b"P5\n\n512 384\n255\n" + bytes(CAMERA.height * CAMERA.width)
    a = decode(raw)
    assert a.shape == CAMERA.shape
    z = Images(CAMERA, a, a)

    def never(*args, **kwargs):
        raise AssertionError

    for second in ((3, 20, z), (2, 3_000_020, z)):
        r = estimate([(1, 10, z), second], matcher=never)
        assert r[0]["methods"]["pnp"]["reason"] == "capture_gap"
    for second in (
        (1, 30, z),
        (2, 10, z),
        (2, 20, Images(replace(CAMERA, offset_px=2.0), a, a)),
    ):
        with pytest.raises(ValueError):
            estimate([(1, 10, z), second], matcher=never)


def test_passive_axis_angle(monkeypatch):
    from . import devon

    monkeypatch.setitem(devon.SEQUENCES, 9, (1, 2))

    def mock(source, key):
        if key == "known-orientations":
            return ["1 0 0 1 1.5707963267948966", "2 1 0 0 0"]
        return ["1 5 4 2", "2 6 7 5"]

    monkeypatch.setattr(devon, "log", mock)
    r, p = reference(None, 9)
    np.testing.assert_allclose(
        r @ np.array([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=1e-8
    )
    np.testing.assert_allclose(p[1], [1.0, 3.0, 3.0])
