import random
import zlib
from dataclasses import replace

import pytest

from rover_replay.clock import Stamp
from rover_replay.guard import Coverage, Gate, Report, VirtualSink, _Write
from rover_replay.records import Profile
from rover_replay.wire import BODY, CRC, SIZE, Contract, Frame, Kind, Source

GOLDEN = "52560303123456789abcdef0000001c8000000030000000400000000000030390078fd7600780200a4e5d7ac"
G = Contract(6001, 6, 1, Source.NAV, 1000, 5000, -13, 2, 30, 5500)
P = Profile.read()


def command(k=Kind.DRIVE, seq=2, t=1040, g=G, **kw):
    f = Frame(
        k,
        g.session,
        g.boot,
        g.generation,
        seq,
        t - g.offset_ms,
        150,
        g.source,
        400 if k == Kind.DRIVE else 0,
        0,
    )
    return replace(f, **kw).encode()


def coverage(t, **kw):
    return replace(Coverage(Stamp(2, t, 1), 1.2, 1.2, 1.0, 0.4, 0.0), **kw)


def grant():
    gate = Gate(P, 2)
    assert Frame.decode(gate.authorize(1000, G, "task")) == G.offer()
    return gate


def armed():
    gate = grant()
    assert gate.receive(1020, command(Kind.ACK, 1, 1010)) == "await_input"
    return gate


def moving():
    gate = armed()
    assert gate.receive(1050, command()) == "pending"
    assert gate.decide(1050, "task", coverage(1040), permit=True).eligible
    return gate


def test_codec():
    raw = bytes.fromhex(GOLDEN)
    f = Frame.decode(raw)
    assert f == Frame(
        Kind.DRIVE, 0x123456789ABCDEF0, 456, 3, 4, 12345, 120, Source.NAV, -650, 120
    )
    assert SIZE == len(raw) == 44 and f.encode() == raw
    for bit in range(SIZE * 8):
        b = bytearray(raw)
        b[bit // 8] ^= 1 << (bit % 8)
        with pytest.raises(ValueError):
            Frame.decode(bytes(b))
    for n in range(SIZE):
        with pytest.raises(ValueError):
            Frame.decode(raw[:n])
    for idx, value in [(0, 0), (2, 2), (3, 0), (3, 4), (38, 8), (39, 1)]:
        b = bytearray(raw[: BODY.size])
        b[idx] = value
        with pytest.raises(ValueError):
            Frame.decode(bytes(b) + CRC.pack(zlib.crc32(b)))


@pytest.mark.parametrize(
    "field,value",
    [
        ("session", 0),
        ("generation", 0),
        ("boot", 0),
        ("mm_s", 1201),
        ("mrad_s", -1801),
        ("sequence", 2**32),
        ("source", 0),
        ("ttl_ms", 151),
        ("kind", Kind.ACK),
    ],
)
def test_limits(field, value):
    with pytest.raises(ValueError):
        replace(Frame.decode(bytes.fromhex(GOLDEN)), **{field: value})


def test_no_revival_lease_heartbeats_and_host_failure():
    gate = moving()
    for i, now in enumerate(range(1070, 1190, 20), 3):
        gate.receive(now, command(Kind.HEARTBEAT, i, now - 4))
        report = gate.decide(now, "task", coverage(now), permit=True)
        assert report.eligible and report.sequence == 2 and report.expires <= 1188
    assert gate.sink.read(1187).eligible
    assert not gate.sink.read(1188).eligible
    assert gate.receive(1190, command(seq=30, t=1180)) == "device_expired"
    assert not gate.sink.read(1191).eligible
    gate = moving()
    assert gate.sink.read(1089).eligible and not gate.sink.read(1090).eligible
    assert not gate.sink.apply(1091, Report(1, 5, 300, 0, 1110, "eligible")).eligible


def test_old_unseen_and_ack_edges():
    assert grant().receive(1020, command()) == "handshake"
    assert grant().receive(1020, command(Kind.ACK, 1, 1002)) == "pre-grant"
    assert grant().receive(1020, command(Kind.ACK, 1, 1019)) == "future"
    assert armed().receive(1050, command(t=1022)) == "pre-grant"
    assert armed().receive(1050, command(t=1040, ttl_ms=12)) == "expired"
    assert armed().receive(1050, command(t=1040, ttl_ms=13)) == "pending"
    assert armed().receive(1050, command(t=200)) == "pre-grant"
    assert moving().receive(1060, command(seq=2, t=1050)) == "sequence"
    assert moving().receive(1060, command(seq=3, t=1050, boot=8)) == "peer"
    assert moving().receive(1060, b"\xab\xcd\x02") == "invalid_frame"
    assert moving().receive(1060, command(Kind.ACK, 3, 1050)) == "handshake"


@pytest.mark.parametrize("kind", [Kind.STOP, Kind.RELEASE])
def test_reordered_stop_release_and_explicit_recovery(kind):
    gate = moving()
    assert gate.receive(1060, command(kind, 1, 1, boot=8)) == kind.name.lower()
    assert gate.receive(1070, command(seq=3, t=1060)) == kind.name.lower()
    assert not gate.sink.read(1071).eligible
    g = replace(G, generation=2, opened=1080)
    with pytest.raises(ValueError):
        gate.authorize(1080, g, "task")
    g = replace(g, session=8000)
    gate.authorize(1080, g, "task")
    gate.receive(1090, command(Kind.ACK, 1, 1085, g))
    assert not gate.decide(1095, "task", coverage(1095), permit=True).eligible
    gate.receive(1100, command(seq=2, t=1095, g=g))
    assert gate.decide(1100, "task", coverage(1100), permit=True).eligible


@pytest.mark.parametrize(
    "c,why",
    [
        (None, "missing_coverage"),
        (coverage(951), "coverage_age"),
        (coverage(1049, forward_m=0.01), "clearance"),
        (coverage(1030, rear_m=float("nan")), "unknown_space"),
        (coverage(1030, speed_mps=-1.0, rear_m=0.5), "clearance"),
        (coverage(1040, speed_mps=2.0), "tracking_limit"),
        (coverage(1030, turn_radps=0.8, sweep_m=0.2), "clearance"),
    ],
)
def test_monitor_after_selection(c, why):
    gate = moving()
    assert gate.decide(1050, "task", c, permit=True).reason == why
    assert gate.contract is None and not gate.sink.read(1050).eligible


def test_link_clock_and_permit():
    gate = moving()
    assert (
        gate.decide(1051, "task", coverage(1051), permit=True, link=False).reason
        == "link_loss"
    )
    assert not gate.decide(1052, "task", coverage(1052), permit=True).eligible
    assert (
        moving().decide(1051, "other", coverage(1051), permit=True).reason
        == "permit_revoked"
    )
    assert (
        moving().decide(1051, "task", coverage(1051), permit=False).reason
        == "permit_revoked"
    )
    assert (
        moving().decide(1049, "task", coverage(1049), permit=True).reason
        == "clock_rewind"
    )


def test_device_and_rollover():
    sink = VirtualSink()
    sink.arm(0, 1)
    assert sink.apply(1, _Write(Report(1, 2, 200, 100, 40, "eligible"), 90, 1)).eligible
    assert not sink.apply(
        5, _Write(Report(1, 1, 200, 100, 44, "eligible"), 90, 5)
    ).eligible
    assert not sink.apply(
        7, _Write(Report(1, 3, 200, 100, 46, "eligible"), 90, 7)
    ).eligible
    assert not sink.read(4).eligible
    with pytest.raises(ValueError):
        sink.arm(8, 2)
    gate = armed()
    assert gate.receive(1050, command(seq=2**32 - 1)) == "pending"
    assert gate.receive(1055, command(seq=1)) == "sequence"


def test_audit_and_queued_write_cannot_renew():
    for invalid in [
        Report(1, 2, 200, 100, 42, "eligible"),
        _Write(Report(1, 2, 200, 100, 42, "eligible"), 95, 2),
        _Write(Report(1, 2, 200, 100, 42, "eligible"), 90, 1),
        _Write(Report(1, 2, 210, 100, 42, "eligible"), 90, 2),
        _Write(Report(1, 3, 210, 100, 42, "eligible"), 41, 2),
    ]:
        sink = VirtualSink()
        sink.arm(0, 1)
        assert sink.apply(
            1, _Write(Report(1, 2, 200, 100, 40, "eligible"), 90, 1)
        ).eligible
        assert not sink.apply(2, invalid).eligible


def test_freshness_property():
    rng = random.Random(8103)
    for _ in range(5000):
        now = rng.randrange(1000, 5200)
        center = now + rng.randrange(-2400, 30)
        if center < G.offset_ms:
            continue
        ttl = rng.randrange(1, 151)
        f = Frame.decode(command(t=center, ttl_ms=ttl))
        valid = (
            1020 < center - 2
            and center + 2 <= now
            and now < min(center - 2 + ttl, 5000)
        )
        if valid:
            assert G.deadline(f, now, 1, after=1020) == min(center - 2 + ttl, 5000)
        else:
            with pytest.raises(ValueError):
                G.deadline(f, now, 1, after=1020)


def test_device_requires_timely_first_write_and_local_ceiling():
    for invalid in [
        _Write(Report(1, 2, 180, 0, 43, "eligible"), 95, 3),  # pre-arm
        _Write(Report(1, 2, 180, 0, 44, "eligible"), 110, 4),  # crosses grant
        _Write(Report(1, 2, 180.5, 0, 44, "eligible"), 100, 4),
        _Write(Report(1, True, 180, 0, 44, "eligible"), 100, 4),
        _Write(Report(1, 2, 180, 0, 44, "eligible"), 100, True),
        _Write(None, 100, 4),
    ]:
        sink = VirtualSink()
        sink.arm(4, 1, closes=100, first_by=30)
        assert not sink.apply(5, invalid).eligible
    sink = VirtualSink()
    sink.arm(1, 1)
    assert not sink.apply(
        5, _Write(Report(1, 2, 180, 0, 42, "eligible"), 154, 3)
    ).eligible
    sink.arm(6, 2, closes=300, first_by=55)
    assert sink.read(54).reason == "await_input"
    assert sink.read(55).reason == "device_expired"
    assert not sink.apply(
        55, _Write(Report(2, 2, 200, 0, 80, "eligible"), 100, 55)
    ).eligible
    with pytest.raises(ValueError):
        sink.arm(56, 2)
    sink.arm(57, 3, closes=60)
    assert sink.apply(57, _Write(Report(3, 2, 200, 0, 60, "eligible"), 60, 57)).eligible
    assert not sink.read(60).eligible


@pytest.mark.parametrize("invalid", [None, True, -1, 2**62, 1.5])
def test_device_unqualified_clock_latches(invalid):
    sink = VirtualSink()
    sink.arm(0, 1)
    assert sink.apply(2, _Write(Report(1, 3, 200, 0, 30, "eligible"), 90, 2)).eligible
    assert sink.read(invalid).reason == "device_clock"
    assert not sink.read(3).eligible
    with pytest.raises(ValueError):
        sink.arm(4, 2)


def test_delayed_decision_cannot_outlive_initial_ack():
    gate = grant()
    assert gate.receive(1020, command(Kind.ACK, 1, 1010, ttl_ms=24)) == "await_input"
    assert gate.receive(1031, command(t=1028)) == "pending"
    assert (
        gate.decide(1032, "task", coverage(1029), permit=True).reason
        == "device_expired"
    )
    assert gate.contract is None
    sink = VirtualSink()
    sink.inhibit("eligible")
    assert not sink.read(1).eligible
