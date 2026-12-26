"""No future observation or solver state may participate in an alert."""

import numpy as np
import pytest

from . import warning, warning_score


def route():
    x = np.arange(161) * 0.02
    return np.stack((x, 0 * x, 0 * x), axis=1)


def sensors():
    applied = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.09, 0.0], [0.1, 0.09, 0.0], [0.2, 0.0, 0.0]]
    )
    raw = applied.copy()
    raw[:, 1] = 0
    motion = np.zeros((6, 3))
    motion[1::2, 0] = 0.90
    return dict(
        applied=applied,
        feedback=raw,
        motion=motion,
        intended=route(),
        origin=np.zeros(3),
    )


def test_constant_body_twist_including_straight_and_reversed_turn():
    q = np.array([0.2, -0.4, np.pi / 2])
    direct = warning.propagate(q, [1.5, 0.5, 0])
    np.testing.assert_allclose(direct[-1], q + [-0.3, 0.9, 0])
    np.testing.assert_allclose(
        warning.propagate(q, [1.5, 0.5, 1e-14]), direct, atol=1e-12
    )
    for rate in (1.0, -1.0):
        turn = warning.propagate(np.zeros(3), [1.0, 0.0, rate])
        t = np.arange(31) / 50
        np.testing.assert_allclose(turn[:, 0], np.sin(t))
        np.testing.assert_allclose(turn[:, 1], rate * (1 - np.cos(t)), atol=1e-12)
        np.testing.assert_allclose(turn[:, 2], rate * t)


def test_exact_release_and_second_confirmation_without_tire_alarms():
    pytest.importorskip("_swept_clearance")
    # The uncorrected left tire overlaps the block. Only the corrected
    # position puts the suspension shaft on a collision course.
    boxes = [[0.96, 0.445, 1.01, 0.47, 0.14]]
    pytest.importorskip("drive_review")
    from . import warning_replay

    monitor, stream = warning_score.observations(sensors(), boxes, 4)
    records = list(stream)
    assert warning.first_alerts(records) == dict(
        twist=200, uncorrected=None, current=None, plan=None, lateral=200, confirmed=400
    )
    assert not records[-1].flags["confirmed"]
    packet = warning_replay.decision(monitor, records[1])
    assert packet["forecast_gaps_m"][0] > 0
    assert min(packet["forecast_gaps_m"]) < 0


def test_prefix_replay_is_unaffected_by_future_or_extra_truth():
    pytest.importorskip("_swept_clearance")
    boxes = [[0.96, 0.445, 1.01, 0.47, 0.14]]
    pytest.importorskip("drive_review")
    from . import warning_replay

    initial = sensors()
    monitor, stream = warning_score.observations(initial, boxes, 4)
    expected = [warning_replay.decision(monitor, r) for r in stream]
    changed = sensors()
    changed["motion"][2:] = np.nan
    changed["applied"][2:] = np.nan
    changed["feedback"][2:] = np.nan
    changed.update(peak=np.ones((1, 11)), poses=np.full((5, 3), np.nan))
    monitor, stream = warning_score.observations(changed, boxes, 4)
    assert [
        warning_replay.decision(monitor, next(stream)) for _ in range(2)
    ] == expected[:2]
    with pytest.raises(ValueError):
        next(stream)


@pytest.mark.parametrize("boxes", [[], [[0.0, 0.0, 0.1, 0.1, 0.2]] * 33])
def test_missing_geometry_warns_only_from_observations(boxes):
    monitor, stream = warning_score.observations(sensors(), boxes, 4)
    assert not monitor.available
    alerts = warning.first_alerts(stream)
    assert alerts.pop("lateral") == 200 and set(alerts.values()) == {None}


def test_reference_frame_and_missing_data():
    origin = np.array([2.0, 1.0, np.pi / 2])
    path = route()
    world = np.column_stack([-path[:, 1], path[:, 0], path[:, 2]]) + origin
    monitor = warning.Monitor(world, origin, [])
    np.testing.assert_allclose(monitor.path, path, atol=1e-14)
    with pytest.raises(ValueError, match="departure"):
        monitor.observe(origin, origin, [0.0, 0.0, 0.1])
    data = sensors()
    data["motion"] = data["motion"][:5]
    _, stream = warning_score.observations(data, [], 4)
    with pytest.raises(ValueError, match="missing"):
        list(stream)


def test_lead_boundaries_and_no_post_strike_credit():
    lead = [601, 600, 200, 199, 1, 0, -1]
    assert [warning_score.grade(800, 800 - t) for t in lead] == [
        "early",
        "timely",
        "timely",
        "late",
        "late",
        "miss",
        "miss",
    ]
    assert warning_score.grade(800, None) == "miss"


def test_nuisance_counts_preserve_failed_arrivals_and_declines():
    rows = []
    for i, (hit, alarm, success, declined) in enumerate(
        [
            (None, None, False, True),
            (None, 0, True, False),
            (None, 200, False, False),
            (200, 0, False, False),
            (200, 200, False, False),
            (400, None, False, False),
        ]
    ):
        summary = dict(
            impact=dict(first_ms=hit), declined=declined, no_contact_success=success
        )
        rows.append(
            warning_score.outcome(
                str(i), True, dict.fromkeys(warning.RULES, alarm), summary
            )
        )
    stats = warning_score.summarize(rows)
    assert stats["requests"] == 6 and stats["departures"] == 5 and stats["strike"] == 3
    assert stats["unstruck"] == 2 and stats["success"] == 1
    rec = stats["controls"]["twist"]
    assert rec["nuisance"] == 2 and rec["nuisance_on_success"] == 1
    assert rec["timely"] == 1 and rec["miss"] == 2
    assert (
        warning_score.STAGES["D"] == "independent"
        and "B" not in warning_score.SUPPLEMENT
    )


def test_diagnostic_separates_lateral_offset_from_longitudinal_lag():
    pytest.importorskip("drive_review")
    from . import warning_replay

    path = route()
    path[:, 1] = 0.5 * path[:, 0]
    info = warning_replay.deviation(1002, np.array([0.80, 0.46, 0.04]), path)
    assert info["same_x_dy_m"] == pytest.approx(0.06)
    assert info["timed_dy_m"] == pytest.approx(-0.041)
    assert info["timed_dx_m"] == pytest.approx(-0.202)
