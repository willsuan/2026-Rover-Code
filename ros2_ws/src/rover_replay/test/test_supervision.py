from dataclasses import replace
import pytest

from rover_replay.clock import Stamp
from rover_replay.geometry import Pose, Footprint
from rover_replay.records import Profile, parse
from rover_replay.supervision import Segment, Status, Supervision
from rover_replay.route_trial import run_route
from rover_replay.tape import Tape, play
from rover_replay.wire import Contract, Source

C = Contract(9, 1, 1, Source.NAV, 0, 90000, 0, 0, 0, 90000)
S = Segment("hills", 1, "post-1", 1, (9.0, 6.0), (0.0, 0.0, 18.0, 14.0), 25000)


def init(s=S, c=C):
    return Supervision("hills", 1, "post-1", (9.0, 6.0), c, s)


def status(ms, up=True):
    return Status(Stamp(1, ms), up, 120.0, True, True)


def read(m, ms, sample, x=6.0, sigma=0.03):
    return m.observe(ms, sample, Pose(x, 5.0, 0.0), sigma, Footprint())


def test_specific_to_approved_local_post():
    for s in (
        None,
        replace(S, task="post-2"),
        replace(S, target=(9.0, 5.0)),
        replace(S, generation=2),
        replace(S, epoch=2),
        replace(S, run_id="other"),
    ):
        with pytest.raises(ValueError, match="segment_binding"):
            init(s)
    with pytest.raises(ValueError, match="segment_binding"):
        init(c=replace(C, source=Source.TELEOP))
    with pytest.raises(ValueError):
        replace(S, limit_ms=30001)
    with pytest.raises(ValueError):
        replace(S, bounds=(4, 5, 5, 6))
    with pytest.raises(ValueError):
        replace(status(40), c2=1)


def test_staleness_and_latched_timer():
    m = init(replace(S, limit_ms=100))
    assert read(m, 40, status(40)) == 120
    assert read(m, 60, status(60, False)) == 140
    assert read(m, 110, status(110)) == 140
    assert read(m, 120, status(120, False)) == 140
    with pytest.raises(ValueError, match="segment_time"):
        read(m, 140, status(140))
    with pytest.raises(ValueError, match="segment_time"):
        read(m, 141, status(141))
    m = init()
    read(m, 20, status(20))
    with pytest.raises(ValueError, match="health_age"):
        read(m, 40, status(20, False))


@pytest.mark.parametrize(
    "sample,why",
    [
        (None, "health_age"),
        (status(0), "health_age"),
        (status(100, False), "disconnected_start"),
        (replace(status(100), stop_path_ok=False), "local_stop_path"),
        (replace(status(100), reserve_s=39.9), "power_reserve"),
        (replace(status(100), thermal_ok=False), "over_temperature"),
    ],
)
def test_unhealthy_input_is_irreversible(sample, why):
    m = init()
    with pytest.raises(ValueError, match=why):
        read(m, 100, sample)
    with pytest.raises(ValueError, match=why):
        read(m, 120, status(120))


def test_health_gap_cannot_be_repaired_by_a_fresh_sample():
    m = init()
    read(m, 0, status(0))
    read(m, 20, status(20, False))
    with pytest.raises(ValueError, match="health_age"):
        read(m, 100, status(100))


def test_progress_and_uncertainty():
    m = init()
    read(m, 0, status(0))
    read(m, 20, status(20, False))
    for ms in range(40, 7000, 20):
        read(m, ms, status(ms))
    assert read(m, 7000, status(7000)) == 7020
    with pytest.raises(ValueError, match="segment_progress"):
        read(m, 7020, status(7020), 7.0)
    m = init()
    read(m, 0, status(0))
    with pytest.raises(ValueError, match="segment_uncertainty"):
        read(m, 20, status(20, False), sigma=0.081)


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("required", "c2_required"),
        ("no_start", "disconnected_start"),
        ("no_power", "power_reserve"),
        ("hot", "over_temperature"),
        ("reserve", "power_reserve"),
        ("frozen", "health_age"),
        ("early", "segment_area"),
        ("edge", "segment_area"),
        ("time", "segment_time"),
        ("stop", "global_stop"),
        ("stop_path", "local_stop_path"),
        ("writer", "link_loss"),
        ("cancel", "cancel"),
        ("blind", "unknown_space"),
        ("fix", "fix_age"),
        ("stall", "stalled"),
    ],
)
def test_faults_inhibit_without_resume(mode, reason):
    s = run_route(211, supervision=mode).summary
    assert s["reason"] == reason and not s["verified"]
    assert not (
        s["false_green"]
        or s["contact"]
        or s["resume_ticks"]
        or s["supervision"]["prohibited_ticks"]
    )
    if mode in ("required", "early", "edge", "no_start", "no_power"):
        assert s["supervision"]["moving_request_unreachable_ticks"] == 0


@pytest.mark.parametrize("mode", ["bounded", "flapping"])
def test_shadow_arrival_with_independent_witness_and_exact_replay(mode):
    t = Tape()
    result = run_route(211, layout="double", mapping=True, supervision=mode, capture=t)
    s = result.summary
    assert s["verified"] and s["independent_in_band"] and not s["false_green"]
    assert s["supervision"]["moving_request_unreachable_ticks"] > 250
    assert s["supervision"]["prohibited_ticks"] == 0
    assert result.trace[-1]["lamp"] == "flashing_green"
    assert all(r["phase"] == "arrived" or r["lamp"] == "red" for r in result.trace)
    raw = t.data(result.journal)
    assert parse(raw.splitlines()[0])["schema"] == "rover-tape-v3-segment"
    assert play(raw, Profile.read()) == result.journal
    t.lines[0] = t.lines[0].replace(b'"limit_ms":25000', b'"limit_ms":0')
    with pytest.raises(ValueError, match="diverged"):
        play(t.data(result.journal), Profile.read())


def test_writer_link_is_mandatory_even_with_an_onboard_segment():
    for mode in ("bounded", "off"):
        s = run_route(211, "radio", supervision=mode).summary
        assert s["reason"] == "link_loss" and not s["verified"]
