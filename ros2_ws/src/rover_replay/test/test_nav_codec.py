"""Exercise actual installed generated types without a ROS context."""

import pytest

try:
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import NavigateToPose

    from rover_replay.geometry import Pose
    from rover_replay.nav_codec import (
        Codec,
        VirtualAction,
        graph,
        read_grid,
        make_grid,
        NODES,
        pose_message,
        uuid,
        from_ll,
        DATUM,
        CONTROL,
        CONTROL_ENU,
    )
    from rover_replay.nav_exercise import (
        case,
        rehearse,
        BLOCKS,
        INTERRUPTS,
        cancel_request,
    )


except ModuleNotFoundError as exc:
    if exc.name not in {"rclpy", "action_msgs", "nav2_msgs", "robot_localization"}:
        raise
    pytest.skip("requires ROS 2 navigation types", allow_module_level=True)


def test_repeated_starts():
    results = rehearse()
    assert not results["middleware"] and not results["physical"]
    assert results["clean_cancels"] == 20
    assert len(results["cases"]) == 20 + len(BLOCKS) + len(INTERRUPTS) + 1
    staged = results["cases"][-1]
    assert (
        staged["status"] == GoalStatus.STATUS_SUCCEEDED and staged["residual_m"] < 0.14
    )


@pytest.mark.parametrize("mode", BLOCKS)
def test_no_goal_on_bad_setup(mode):
    report = case(510, mode)
    assert not report["accepted"] and report["reason"] == BLOCKS[mode]
    assert not any("Feedback" in name for name in report["types"])


@pytest.mark.parametrize("mode", INTERRUPTS)
def test_hold_on_loss(mode):
    report = case(741, mode)
    assert report["accepted"] and report["reason"] == INTERRUPTS[mode]
    assert report["status"] == GoalStatus.STATUS_ABORTED


def test_grid_corners_and_known_control():
    codec = Codec()
    grid = make_grid(500)
    grid.data[60 * 124 + 80] = -1
    terrain = read_grid(codec(grid), 500)
    assert terrain.point((0, 0)) == (0.0625, 0.0625)
    assert terrain.blocked[60, 80]
    assert from_ll(codec, CONTROL, DATUM) == pytest.approx(CONTROL_ENU, abs=0.001)
    grid.data[25] = 13
    with pytest.raises(ValueError, match="grid_contract"):
        read_grid(codec(grid), 500)


def test_cancel_acknowledgement_is_not_a_result():
    codec = Codec()
    act = VirtualAction(codec, read_grid(codec(make_grid(500)), 500))
    p = Pose(2.0, 2.0, 0.0)
    ready = graph(codec, 500, p, NODES)
    goal = NavigateToPose.Goal(pose=pose_message(Pose(4.0, 4.0, 0.0), 500))
    ident = uuid(56)
    req = NavigateToPose.Impl.SendGoalService.Request(goal_id=ident, goal=goal)
    assert act.send(req, 500, p, ready).accepted
    assert act.cancel(cancel_request(ident)).return_code == 0
    get = NavigateToPose.Impl.GetResultService.Request
    with pytest.raises(ValueError, match="pending"):
        act.result(get(goal_id=ident))
    with pytest.raises(ValueError, match="unknown_goal"):
        act.result(get(goal_id=uuid(5)))
    act.complete_cancel(600, p, ready)
    assert act.result(get(goal_id=ident)).status == GoalStatus.STATUS_CANCELED
    with pytest.raises(ValueError, match="inactive"):
        act.update(700, p, ready)
