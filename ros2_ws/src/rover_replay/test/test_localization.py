import math
from dataclasses import replace

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.fusion_trial import fusion_trial
from rover_replay.geodesy import Datum, Geodetic
from rover_replay.geometry import Pose, wrap
from rover_replay.localization import Fix, Localizer, Motion


def test_wgs84_against_offline_proj():
    # Reference EPSG:4979 -> EPSG:4978 from PROJ, longitude first.
    point = Geodetic(40, -105, 1600)
    assert point.ecef() == pytest.approx(
        (-1266643.1360427, -4727176.53876973, 4079014.03237587), abs=0.00001
    )
    d = Datum(point, "A")
    control = Geodetic(40.00007, -104.9998, 1602)
    expected = (17.08304, 7.77440, 1.99997)
    d.check(control, expected, tolerance_m=0.001)
    assert d.from_ll(point, "A") == pytest.approx((0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        d.from_ll(point, "B")
    with pytest.raises(ValueError):
        d.check(control, (-17.0, 7.8, 2.0))
    with pytest.raises(ValueError):
        Geodetic(40, -105, 1600, "altitude_MSL")
    with pytest.raises(ValueError):
        d.from_ll(Geodetic(-40, 75, 1600), "A")
    across = Datum(Geodetic(0, 179.99999, 0), "t")
    assert across.from_ll(Geodetic(0, -179.99999, 0), "t")[0] == pytest.approx(
        2.22639, abs=0.00001
    )


def new():
    return Localizer(Pose(1.0, 2.0, 0.0), 1, "A")


def sample(t):
    return Motion(Stamp(1, t), (5.0,) * 6, 0.0)


def fix(t):
    return Fix(Stamp(1, t), 1.22 + 0.7 * t / 1000, 1.92, 0.05, "A", 0.0, 0.02)


def test_correct_at_capture_replay_to_now():
    instant, late = new(), new()
    obs = replace(fix(40), east=1.38, heading=0.05)
    for ms in range(20, 301, 20):
        for e in (instant, late):
            e.motion(sample(ms))
        if ms == 40:
            assert instant.fix(obs, ms).accepted
    before = late.local
    assert late.at(Stamp(1, 30)).x == pytest.approx(0.021)
    assert late.fix(obs, 300).accepted
    assert late.local == before
    a, b = instant.global_pose, late.global_pose
    assert (a.x, a.y, a.yaw) == pytest.approx((b.x, b.y, b.yaw))
    assert np.allclose(instant.covariance, late.covariance)
    assert min(np.linalg.eigvalsh(late.covariance)) > 0
    c = late.map_odom.compose(late.local)
    assert (c.x, c.y, c.yaw) == pytest.approx((b.x, b.y, b.yaw))
    assert late.fix(obs, 300).reason == "order"
    assert late.health(300) == "ok" and late.health(360) == "motion_age"


def test_heading_wrap_and_antenna_offset():
    p = Pose(3.0, 1.0, math.pi - 0.008)
    e = Localizer(p, 1, "A")
    a, b = p.point(*e.antenna)
    result = e.fix(Fix(Stamp(1, 0), a, b, 0.02, "A", -math.pi + 0.003, 0.01), 0)
    assert result.accepted and result.heading_used
    assert abs(wrap(e.global_pose.yaw - p.yaw)) < 0.015


def test_dropped_and_outlier_fix():
    e = new()
    for ms in range(20, 501, 20):
        e.motion(sample(ms))
    assert e.fix(fix(100), 500).reason == "age"
    assert e.fix(fix(301), 500).reason == "missing_transform"
    assert e.fix(replace(fix(320), datum="B"), 500).reason == "datum"
    assert e.fix(replace(fix(320), sigma_m=0.0), 500).reason == "quality"
    assert e.fix(replace(fix(320), east=100.0), 500).reason == "innovation"
    result = e.fix(replace(fix(400), heading=1.5), 500)
    assert result.accepted and not result.heading_used
    for ms in range(520, 1901, 20):
        e.motion(sample(ms))
    assert e.health(1900) == "fix_age"
    for t in (Stamp(1, 800), Stamp(1, 1901), Stamp(2, 1900)):
        with pytest.raises(ValueError):
            e.at(t)


def test_invalid_motion_latches():
    for bad in [
        sample(0),
        sample(65),
        replace(sample(20), stamp=Stamp(2, 20)),
        replace(sample(20), gyro_radps=1.0),
        replace(sample(20), rates=(float("nan"),) * 6),
    ]:
        e = new()
        with pytest.raises(ValueError):
            e.motion(bad)
        assert e.health(20) == "sensor_fault"
        with pytest.raises(ValueError):
            e.motion(sample(40))


@pytest.mark.parametrize("seed", [3344, 722, 86])
def test_matched_fusion(seed):
    result = fusion_trial(seed, 1100)
    m = result["metrics"]
    assert result["jumps"] >= 4 and not result["jumps_accepted"]
    assert m["capture"]["p95_m"] < 0.09
    assert m["capture"]["rmse_m"] < 0.45 * m["restamped"]["rmse_m"]
    assert m["capture"]["p95_rad"] < 0.5 * m["dead"]["p95_rad"]
