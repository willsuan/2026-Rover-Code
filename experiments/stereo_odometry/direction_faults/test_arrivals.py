"""Generated clock and orientation examples. No traverse files are needed."""

from dataclasses import replace

import numpy as np
import pytest

from rover_replay.records import canonical
from ..attitude import Reading, exp
from ..sky import methods, observations, sun
from . import arrivals, bench, score, study


def sample(n=240):
    stamp = 1_214_931_600_000_000
    times = tuple(stamp + i * 125_000 for i in range(n + 1))
    events = []
    steps = []
    for i, t in enumerate(times[1:]):
        when = t - (40_000 if i % 2 else 110_000)
        if i % 3 == 0:
            events.append(Reading(when, "sun", tuple(sun.DEVON.direction(when))))
        events.append(Reading(when, "tilt", (0.0, 0.0, -1.0)))
        pose = np.eye(4)
        pose[:3, :3] = exp([0.0, 0.0, 0.00035])
        pose[:3, 3] = [0.18, 0.01, 0.0]
        steps.append(pose)
    return observations.Session(
        12, "reduced", "fixture", np.eye(3), times, tuple(steps), tuple(events), n, None
    )


def test_clean_delivery_reproduces_original_observers_and_increments():
    session = sample(22)
    before = canonical([x.tolist() for x in session.turns])
    check = methods.run(session, "clean", arrivals.READERS)
    candidate = arrivals.evaluate(session, "clean")
    assert canonical(candidate["estimates"]) == canonical(check["forecasts"])
    assert before == canonical([x.tolist() for x in session.turns])
    for fault in ("occluded", "jumps", "bias", "no_sun"):
        trial = arrivals.evaluate(session, fault)
        assert trial["estimates"]["vision"] == candidate["estimates"]["vision"]
    blind = arrivals.evaluate(session, "no_vectors")
    assert blind["round_trip_peak_m"] >= 0.0
    assert blind["received"] == {}
    assert blind["estimates"]["steady"]["counts"] == {}


def test_transport_keeps_original_acquisition_times_and_counts_expired_packets():
    session = sample()
    received = arrivals.schedule(session, "transport")
    all_readings = set(session.events)
    for t, packet in zip(session.stamps[1:], received.batches, strict=True):
        for e in packet:
            assert e in all_readings
            delay = arrivals.latency((e.time_us - session.stamps[0]) * 1e-6)
            assert e.time_us + delay <= t
    for key in ("tilt", "sun"):
        kept = [e.time_us for p in received.batches for e in p if e.source == key]
        assert np.all(np.diff(kept) > 0)
        assert len(kept) + received.edits.get("after_end_" + key, 0) == sum(
            e.source == key for e in session.events
        )
    trial = arrivals.advance(session, "steady", received)
    assert trial["counts"]["expired_tilt"] > 0
    assert received.edits["queued_tilt"] > 0
    assert received.edits["after_end_tilt"] == 1


def test_combined_omission_and_mount_rotation_have_separate_effects():
    session = sample()
    masked = arrivals.schedule(session, "combined")
    assert masked.edits["omitted_sun"] > 0
    assert masked.edits["changed_tilt"] == session.intervals
    for group in masked.batches:
        for e in group:
            elapsed = (e.time_us - session.stamps[0]) * 1e-6
            assert e.source != "sun" or not (6 <= elapsed % 19 < 10)
            assert np.linalg.norm(e.camera_vector) == pytest.approx(1.0)
    common = arrivals.schedule(session, "mount")
    old = np.asarray([e.camera_vector for e in session.events])
    new = np.asarray([e.camera_vector for group in common.batches for e in group])
    assert not np.array_equal(old, new)
    np.testing.assert_allclose(new[:12] @ new[:12].T, old[:12] @ old[:12].T, atol=1e-12)
    assert set(common.edits) == {"changed_sun", "changed_tilt"}


def test_break_or_clock_mismatch_cannot_become_a_sensor_experiment():
    session = sample(3)
    rows = [
        dict(
            stamp_us=t,
            accepted=i > 0,
            transform=session.turns[i - 1].tolist() if i else None,
        )
        for i, t in enumerate(session.stamps)
    ]
    same = study.session(session, rows)
    assert np.array_equal(same.turns, session.turns)
    with pytest.raises(ValueError, match="missing camera"):
        study.session(replace(session, break_reason="capture_gap"), rows)
    rows[1]["accepted"] = False
    with pytest.raises(ValueError, match="missing camera"):
        study.session(session, rows)
    rows[1].update(accepted=True, stamp_us=0)
    with pytest.raises(ValueError, match="unpaired"):
        study.session(session, rows)


def test_grid_and_camera_thresholds():
    grid = set(study.cases())
    assert len(grid) == 2 * 4 * 4 * 9
    assert {case[0] for case in grid} == {12, 20}
    with pytest.raises(ValueError, match="incomplete"):
        score.comparison({})

    def metrics(x):
        return dict(
            horizontal_m=dict(rms=x),
            last=dict(horizontal_m=x),
            bearing_deg=dict(p95=0.2),
            chord_error_m=dict(p95=0.04),
            error25_m=dict(p95=0.08),
        )

    base, good = metrics(1.0), metrics(0.9)
    assert score.camera_change(base, good)["passed"]
    good["bearing_deg"]["p95"] = 0.221
    assert not score.camera_change(base, good)["passed"]
    good["bearing_deg"]["p95"] = 0.2
    good["error25_m"]["p95"] = 0.0901
    assert not score.camera_change(base, good)["passed"]


def test_timed_update_requires_exact_path_and_counts():
    session = sample(20)
    delivered = arrivals.schedule(session, "combined")
    estimate = arrivals.advance(session, "steady", delivered)
    ns = bench.sample(session, "steady", delivered.batches, estimate)
    assert len(ns) == 20 and min(ns) > 0
    estimate["path"][-1][0] += 1e-8
    with pytest.raises(ValueError, match="different timed"):
        bench.sample(session, "steady", delivered.batches, estimate)
