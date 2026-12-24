"""A plausible depth map is insufficient evidence of a particular exposure."""

from dataclasses import replace

import numpy as np
import pytest

from rover_replay.clock import Stamp
from rover_replay.records import digest
from rover_replay.stereo_burst import Stream, Trigger, Exposure, Witness, StationaryGate

CAM = Stream("camera-4", "bench-v3", "left_optical", 4, 8, 16)


def samples():
    packets = []
    witnesses = []
    for i in range(5):
        t = Stamp(2, 120 + 20 * i, 2)
        index = Trigger("site-a", CAM, 11 + i, t, replace(t, ms=t.ms + 2))
        view = np.full((4, 8), 700 + i, "<u2")
        packets.append(Exposure.capture(index, view, t.ms + 6))
        witnesses.append(
            Witness(
                index,
                digest(view.tobytes()),
                t,
                t.ms + 4,
                (0.0,) * 6,
                0.001,
                (0.0, 0.0),
            )
        )
        view[:] = 0
    return packets, witnesses


def check(p, w, gate=None, **kw):
    g = gate or StationaryGate("site-a", CAM, 2)
    return g.take(
        p, w, latest=kw.get("latest", p[-1].trigger), now_ms=kw.get("now", 210)
    )


def test_consumption_rechecks_newest_receipt_and_age():
    p, w = samples()
    g = StationaryGate("site-a", CAM, 2)
    a = check(p, w, g)
    assert a.expires_ms == 218
    np.testing.assert_array_equal(
        a.current(now_ms=217, latest=p[-1].trigger)[:, 0, 0], np.arange(700, 705)
    )
    with pytest.raises(ValueError):
        a.frames.setflags(write=True)
    for now, t in ((218, p[-1].trigger), (210, p[-2].trigger), (209, p[-1].trigger)):
        with pytest.raises(ValueError):
            a.current(now_ms=now, latest=t)
    with pytest.raises(ValueError, match="reused"):
        check(p, w, g)
    with pytest.raises(ValueError, match="stale"):
        check(p, w, now=218)
    with pytest.raises(ValueError):
        check(p, w, now=205)


def test_randomized_interior_substitutions_do_not_survive_receipt_check():
    p, w = samples()
    rng = np.random.default_rng(15341)
    for i in range(200):
        k = int(rng.integers(5))
        changed = p.copy()
        flat = rng.integers(180, 990, size=(4, 8), dtype=np.uint16)
        changed[k] = Exposure.capture(p[k].trigger, flat, p[k].received_ms)
        with pytest.raises(ValueError, match="changed after capture"):
            check(changed, w)
    # An upstream source presenting consistent but wrong pictures defeats
    # association alone. Keep that limitation executable.
    witness = list(w)
    witness[k] = replace(w[k], sha256=digest(changed[k].payload))
    np.testing.assert_array_equal(check(changed, witness).frames[k], flat)


def test_failed_attempt_cannot_be_reused():
    p, w = samples()
    g = StationaryGate("site-a", CAM, 2)
    with pytest.raises(ValueError, match="incomplete"):
        check(p[1:], w, g)
    with pytest.raises(ValueError, match="reused"):
        check(p, w, g)
    with pytest.raises(ValueError):
        check(p, w, g, now=209)


@pytest.mark.parametrize(
    "cause",
    [
        "swap",
        "history",
        "calibration",
        "serial",
        "frame",
        "units",
        "session",
        "epoch",
        "right_epoch",
        "older",
        "gap",
        "blur",
        "latch",
        "feedback",
        "clock",
        "receipt",
        "witness_order",
        "duplicate",
        "blank",
        "reverse",
        "spin",
        "intent",
        "physical",
        "witness_only",
        "source",
    ],
)
def test_failures(cause):
    p, w = samples()
    t = p[1].trigger
    a = w[1]
    latest = p[-1].trigger
    if cause == "swap":
        p[1], p[2] = p[2], p[1]
    elif cause == "history":
        w = w[::-1]
    elif cause in ("calibration", "serial", "frame", "units"):
        key = "units_per_pixel" if cause == "units" else cause
        t = replace(t, stream=replace(CAM, **{key: 8 if cause == "units" else "other"}))
    elif cause == "session":
        t = replace(t, session="site-b")
    elif cause == "epoch":
        t = replace(t, left=Stamp(1, 140))
    elif cause == "right_epoch":
        t = replace(t, right=Stamp(1, 142))
    elif cause == "older":
        latest = p[-2].trigger
    elif cause == "gap":
        t = replace(t, sequence=20)
    elif cause == "blur":
        t = replace(t, right=Stamp(2, 147, 2))
        p[1] = replace(p[1], received_ms=152)
    elif cause == "latch":
        a = replace(a, measured=Stamp(2, 134, 2))
    elif cause == "feedback":
        a = replace(a, measured=Stamp(2, 215, 1))
    elif cause == "clock":
        t = replace(t, left=Stamp(2, 124), right=Stamp(2, 124))
        a = replace(a, measured=Stamp(2, 124))
    elif cause == "receipt":
        p[1] = replace(p[1], received_ms=140)
    elif cause == "witness_order":
        w[0] = replace(w[0], received_ms=157)
    elif cause in ("duplicate", "blank"):
        data = p[2].payload if cause == "duplicate" else bytes(len(p[1].payload))
        p[1] = replace(p[1], payload=data)
        a = replace(a, sha256=digest(data))
    elif cause == "reverse":
        a = replace(a, wheel_rad_s=(-0.301, 0.0, 0.0, 0.0, 0.0, 0.0))
    elif cause == "spin":
        a = replace(a, yaw_rad_s=0.061)
    elif cause == "intent":
        a = replace(a, requested_m_s=(0.0, 0.001))
    elif cause == "physical":
        p[1] = None
    elif cause == "witness_only":
        w[1] = replace(a, trigger=replace(t, sequence=1))
    elif cause == "source":
        latest = replace(latest, session="unknown")
    if cause not in ("swap", "history", "physical", "witness_only"):
        p[1] = replace(p[1], trigger=t)
        w[1] = replace(a, trigger=t)
    with pytest.raises(ValueError):
        check(p, w, latest=latest)


def test_malformed_payloads_and_measurements():
    p, w = samples()
    for value in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            replace(w[0], yaw_rad_s=value)
    for data in (bytearray(64), b"truncated"):
        with pytest.raises(ValueError):
            replace(p[0], payload=data)
    with pytest.raises(ValueError):
        Exposure.capture(p[0].trigger, np.zeros((4, 8), ">u2"), 126)
