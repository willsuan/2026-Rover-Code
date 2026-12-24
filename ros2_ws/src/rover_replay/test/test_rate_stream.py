from dataclasses import replace
import math
import numpy as np
import pytest
from rover_replay import rate_stream as R, local_motion as L


def row(p, i):
    channels = L.LOCATIONS[p.layout]
    t = p.first_ms + i * 20
    m = max(i - R.ZERO, 0)
    return R.Reading(
        p.key,
        channels,
        i,
        R.Stamp(p.epoch, t, 1),
        t + 2,
        True,
        m == 0,
        (0.0, 0.0) if not m else (0.15, 0.2),
        tuple([0.01 + m * 0.03] * len(channels)),
        0.002 + m * 0.005,
    )


def setup(layout="six", count=105):
    p = R.Launch("trial", "sensor", "fixture", layout, 7, 700)
    stream = R.Stream(p)
    for i in range(count):
        x = row(p, i)
        z = stream.add(x, now_ms=x.received_ms)
        assert not z.fault
        if i < 105:
            assert z.motion is None
    return p, stream, row(p, count)


@pytest.mark.parametrize("layout", L.LOCATIONS)
def test_calibrated_exact_edges_and_renewal(layout):
    p, s, x = setup(layout)
    a = L.Reader(layout)
    for i in range(105, 116):
        x = row(p, i)
        z = s.add(x, now_ms=x.received_ms)
        assert z.current(p.key, x.received_ms)
        assert not z.current(p.key, z.expires_ms)
        assert not z.current("other", x.received_ms)
        if i % 5 == 0:
            mid = i - 100 - 2.5
            expected = a.feed(
                (0.15, 0.2), tuple([mid * 0.03] * len(x.rates)), mid * 0.005
            )
            assert z.motion == expected
            assert z.measured_ms == x.taken.ms
        assert z.motion == expected
    last = s.check(x.taken.ms + 39)
    assert last.current(p.key, last.checked_ms)
    assert s.check(x.taken.ms + 40).fault == "missing_rate"
    assert not s.check(0).motion


@pytest.mark.parametrize(
    "change",
    [
        dict(index=106),
        dict(index=True),
        dict(healthy=1),
        dict(launch="other"),
        dict(healthy=False),
        dict(request=(0.5, math.nan)),
        dict(rates=(0.0,) * 5),
        dict(channels=("FR", "MR", "RR", "FL", "ML", "RL")),
        dict(horizontal_yaw_rad_s=math.inf),
        dict(horizontal_yaw_rad_s=True),
        dict(rates=(float("nan"),) * 6),
        dict(taken=R.Stamp(5, 2800)),
        dict(taken=R.Stamp(7, 2801)),
        dict(received_ms=2800),
        dict(received_ms=2840),
    ],
)
def test_latches_and_clears_on_bad_data(change):
    p, s, x = setup()
    failure = s.add(replace(x, **change), now_ms=x.received_ms)
    assert failure.fault and failure.motion is None
    assert failure == s.add(x, now_ms=x.received_ms + 1)


def test_expiry_reorder_and_stationary_evidence():
    for mod in [
        dict(known_stationary=False),
        dict(rates=(0.4,) * 6),
        dict(request=(1.0e-8, 0.0)),
    ]:
        _, s, x = setup(count=36)
        assert s.add(replace(x, **mod), now_ms=x.received_ms).fault == "rate_origin"
    _, s, x = setup()
    assert s.add(x, now_ms=x.taken.ms + 19).fault == "rate_clock"
    for t in [0, True, -1]:
        _, s, x = setup(count=106)
        z = s.check(t)
        assert z.fault and not z.motion
    _, s, x = setup(count=106)
    assert s.add(x, now_ms=x.taken.ms + 1).fault
    _, s, x = setup(count=106)
    assert s.check(x.taken.ms + 15).motion
    assert s.add(x, now_ms=x.taken.ms + 4).fault == "time_reversed"


def test_zero_must_have_low_bias_and_launch_identity():
    p, s, x = setup(count=0)
    assert p.key != replace(p, epoch=8).key
    assert p.key != replace(p, calibration="other").key
    for i in range(R.ZERO + 1):
        x = replace(row(p, i), rates=(0.14,) * 6)
        z = s.add(x, now_ms=x.received_ms)
    assert z.fault == "rate_bias"
    with pytest.raises(ValueError):
        replace(p, first_ms=2**63 - 1)
    with pytest.raises(ValueError):
        replace(p, layout="front")


def test_end_of_profile_expires_and_refuses_extension():
    p, s, x = setup("none", count=101)
    for i in range(101, R.LAST + 1):
        v = replace(row(p, i), horizontal_yaw_rad_s=0.0)
        z = s.add(v, now_ms=v.received_ms)
        assert not z.fault
    assert np.isfinite(z.motion.pose.x)
    assert s.check(z.expires_ms).motion is None
    v = row(p, R.LAST + 1)
    assert s.add(v, now_ms=z.expires_ms + 1).fault == "rate_order"
