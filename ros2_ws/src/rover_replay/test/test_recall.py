import math
from dataclasses import replace

import pytest

from rover_replay.breadcrumb import Route, Breadcrumbs, Follower
from rover_replay.clock import Stamp
from rover_replay.exchange import task_records
from rover_replay.geometry import Pose
from rover_replay.recall import Order
from rover_replay.recall_trial import run_recall
from rover_replay.records import Journal, Profile
from rover_replay.tape import Tape, inspect_tape, play


def test_reverse_history_clipping_and_singularity():
    history = Breadcrumbs()
    for i in range(20):
        history.add(i * 20, Pose(0.15 * i, 0.0, math.pi))
    trail = history.close(1.34)
    assert trail.length == pytest.approx(1.34)
    assert trail.points[-1] == pytest.approx((1.51, 0.0))
    with pytest.raises(ValueError):
        history.close(None)
    with pytest.raises(ValueError):
        history.add(400, Pose(3.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        trail.prefix(1.5)
    with pytest.raises(ValueError):
        Route.make([(0.0, 0.0), (0.45, 0.0)])
    broken = Breadcrumbs()
    broken.add(0, Pose(2.0, 2.0, 0.0))
    with pytest.raises(ValueError):
        broken.add(80, Pose(2.0, 2.0, 0.0))


def test_no_global_nearest_shortcut_at_crossing():
    points = [(i * 0.10, 0.0) for i in range(13)]
    points.extend(
        ((1.2, 0.2), (0.9, 0.2), (0.6, 0.2), (0.6, 0.0), (0.6, -0.2), (0.6, -0.4))
    )
    trail = Route.make(points)
    follower = Follower(trail, 0)
    for i in range(1, 7):
        p = follower.update(i * 20, Pose(i * 0.10, 0.0, 0.0), 0.03)
        assert p.speed > 0 and follower.arc == pytest.approx(i * 0.1)
    with pytest.raises(ValueError, match="return_corridor"):
        follower.update(140, Pose(0.6, -0.4, 0.0), 0.03)
    with pytest.raises(ValueError, match="return_corridor"):
        Follower(trail, 0).update(20, Pose(0.1, 0.0, 0.0), 0.1)


def test_order_shape():
    order = Order("recall", "run", "post-2", 1, Stamp(1, 40, 1), 1, 5.0)
    for opts in [
        dict(metres=math.nan),
        dict(metres=True),
        dict(action="teleop"),
        dict(request=0),
        dict(generation=True),
    ]:
        with pytest.raises(ValueError):
            replace(order, **opts)


@pytest.mark.parametrize("metres", [None, 3.5])
def test_stop_then_return_without_post_credit(metres):
    tape = Tape()
    r = run_recall(metres=metres, at_ms=25500, layout="double", capture=tape)
    s = r.summary
    assert s["returned"] and s["truth_pass"] and not s["false_return"]
    assert s["requested_ms"] < s["rest_ms"] < s["confirm_ms"] == s["grant_ms"]
    assert s["first_return_ms"] >= s["grant_ms"] + 40 and s["grant_at_rest"]
    assert not s["green_after_recall"] and not s["prohibited_ticks"]
    assert s["max_deviation_m"] < 0.18 and s["final_error_m"] < 0.25
    raw = tape.data(r.journal)
    assert b'"pose":' not in raw and b'"obstacles"' not in raw
    journal, ticks = inspect_tape(raw, Profile.read())
    assert r.journal == journal
    Journal.check(journal, Profile.read())
    assert {x.generation for x in ticks} == {1, 2}
    assert {x.task_id for x in ticks} == {"post-2", "retrace-2"}
    assert all(
        not x.report.eligible and x.applied_mps == (0.0, 0.0)
        for x in ticks
        if s["requested_ms"] <= x.ms < s["grant_ms"] + 40
    )
    with pytest.raises(ValueError, match="single post"):
        task_records(journal, ticks, {}, Profile.read())


@pytest.mark.parametrize(
    "fault,why",
    [
        ("missing", "recall_timeout"),
        ("early", "recall_confirmation"),
        ("old", "recall_confirmation"),
        ("different", "recall_confirmation"),
        ("writer", "link_loss"),
        ("stop", "global_stop"),
        ("stop_wait", "global_stop"),
        ("blind", "unknown_space"),
        ("blocked", "clearance"),
        ("no_fix", "fix_age"),
        ("host", "invalid_sensor"),
        ("repeated", "unexpected_order"),
        ("cancel", "cancel"),
        ("witness", "return_fix"),
        ("tf", "tf_ownership"),
        ("airborne", "clock_or_aircraft"),
    ],
)
def test_fault_never_credits_return(fault, why):
    r = run_recall(fault=fault)
    s = r.summary
    assert s["trigger_ms"] is not None and s["reason"] == why
    assert not (
        s["returned"]
        or s["false_return"]
        or s["contact"]
        or s["prohibited_ticks"]
        or s["green_after_recall"]
    )
    if fault in ("missing", "early", "old", "different", "stop_wait"):
        assert s["grant_ms"] is None and not s["return_request_ticks"]


def test_excess_distance_and_rejected_confirmation_replay():
    s = run_recall(metres=100.0).summary
    assert s["reason"] == "outside_trail" and s["grant_ms"] is None
    t = Tape()
    r = run_recall(fault="old", capture=t)
    assert play(t.data(r.journal), Profile.read()) == r.journal
    t.lines = [
        line.replace(b'"action":"confirm"', b'"action":"recall"') for line in t.lines
    ]
    with pytest.raises(ValueError, match="diverged"):
        play(t.data(r.journal), Profile.read())


def test_path_score_matches_full_recurrence_and_preserves_order():
    from rover_replay.path_score import distance
    import random

    rng = random.Random(83114)
    for _ in range(150):
        a, b = (
            [
                (rng.uniform(-1, 1), rng.uniform(-1, 1))
                for i in range(rng.randint(1, 40))
            ]
            for _ in range(2)
        )
        cost = [[math.inf] * (len(b) + 1) for _ in range(len(a) + 1)]
        cost[0][0] = 0.0
        for i, x in enumerate(a, 1):
            for j, y in enumerate(b, 1):
                cost[i][j] = max(
                    math.dist(x, y),
                    min(cost[i - 1][j - 1], cost[i - 1][j], cost[i][j - 1]),
                )
        assert distance(a, b) == pytest.approx(cost[-1][-1])
        assert distance(a, b) == distance(b, a)
    p = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]
    assert distance(p, p[::-1]) == 1.0
    assert distance(p, p[:2] + p[1:]) == 0.0
    with pytest.raises(ValueError):
        distance([], p)


def test_wait_for_rest_at_a_hairpin():
    path = Route.make(
        [
            (0.0, 0.0),
            (0.25, 0.0),
            (0.50, 0.0),
            (0.75, 0.0),
            (0.5, 0.04),
            (0.25, 0.08),
            (0.0, 0.12),
        ]
    )
    f = Follower(path, 0)
    assert f.turns == pytest.approx((0.75,))
    for i in range(1, 5):
        f.update(i * 20, Pose(0.15 * i, 0.0, 0.0), 0.02)
    near = Pose(0.73, 0.0, 0.0)
    for i in range(5, 10):
        result = f.update(i * 20, near, 0.02, speed=0.12, turn=0.0)
        assert result.state == "turn_hold" and result.speed == result.yaw_rate == 0.0
    assert f.passed == 0
    for i in range(10, 15):
        f.update(i * 20, near, 0.02, speed=0.0, turn=0.01)
    assert f.passed == 1
    assert f.update(300, near, 0.02, speed=0.0, turn=0.01).state == "turning"


@pytest.mark.parametrize("seed,ms", [(731178, 20900), (731190, 25000)])
def test_replan_fold_does_not_skip_turn(seed, ms):
    r = run_recall(seed, layout="double", at_ms=ms)
    assert (
        r.summary["returned"]
        and r.summary["truth_pass"]
        and r.summary["turns_completed"] > 0
    )
    assert b'"kind":"turn_rest"' in r.journal
