"""Exercise the measurement boundary and reviewable preflight decisions."""

from types import SimpleNamespace

import numpy as np
import pytest

from corridor_study import paths
from terrain_forecast import preview

from . import geometry, model, planner


def weights():
    return model.Residuals(
        np.zeros((model.MORPHOLOGY, 5)), np.zeros((model.MOTION, paths.SAMPLES, 2))
    )


def example():
    risk = np.zeros((48, 52), dtype="f4")
    height = np.zeros_like(risk)
    height[:] = 0.12
    frame = preview.Preview(
        np.stack([risk, np.ones_like(risk)]), (0.0, 0.0, -0.415), 7000, ""
    )
    return frame, SimpleNamespace(risk=risk, height=height)


def select(frame, prediction):
    return planner.select(
        paths.Route(3.0, 0.0, 0.0),
        np.zeros(3),
        frame,
        prediction,
        weights(),
        native=False,
    )


def test_missing_plane_and_empty_observation_never_add_support():
    frame, prediction = example()
    prediction.risk[28:36, 12:18] = 1
    assert (
        select(preview.unknown("no_plane", 0), prediction).proposal.reason == "no_plane"
    )
    frame.field[1] = 0.0
    assert select(frame, prediction).proposal.reason == "insufficient_forward_support"


def test_no_inferred_block_preserves_requested_route():
    result = select(*example())
    assert not result.proposal.held and not result.proposal.changed
    assert result.boxes.shape == (0, 5)
    assert result.proposal.chosen_gap is None


def test_mask_to_metres_and_bounded_correction():
    _, prediction = example()
    prediction.risk[28:36, 12:18] = 1
    prediction.risk[0, 1] = 0.9
    box = weights().boxes(prediction.risk, prediction.height)
    np.testing.assert_allclose(box, [[1.1, 0.2, 1.4, 0.6, 0.12]])
    with pytest.raises(ValueError):
        weights().boxes(prediction.risk * np.nan, prediction.height)


def test_endpoint_hold_and_finite_wheel_demand():
    pytest.importorskip("_swept_clearance")
    frame, prediction = example()
    prediction.risk[30:36, 38:45] = 1
    stopped = select(frame, prediction)
    assert stopped.proposal.reason == "terminal_clearance"
    assert stopped.proposal.command is None
    assert stopped.endpoint[0, 1] < 0
    prediction.risk[:] = 0
    prediction.risk[30:36, 12:18] = 1
    result = select(frame, prediction)
    plan = result.proposal
    assert plan.changed and plan.original_gap < 0
    assert plan.chosen_gap >= planner.CFG.reserve
    assert plan.chosen_gap > result.sampling
    assert plan.demand <= planner.BUDGET
    assert plan.support >= planner.CFG.min_support
    np.testing.assert_allclose(plan.command.poses[-1], [3.0, 0.0, 0.0], atol=1.0e-14)
    assert plan.command.feedforward.shape == (72, 2)
    poses = planner.interpolate(plan.command.poses[None])
    assert geometry.clearance(poses, result.boxes).min() >= plan.chosen_gap


def test_tracking_model_perturbs_only_lateral_position_and_yaw():
    m = weights()
    motion = m.tracking.copy()
    motion[0, :, :] = 1.0
    fitted = model.Residuals(m.edges, motion)
    route = paths.Route(2.9, 0.2, 0.05)
    curves = paths.geometry(route, np.zeros((1, 3)))
    path = curves.path.copy()
    forecast = fitted.forecast(route, curves.controls, np.zeros(3), path)
    np.testing.assert_array_equal(path, curves.path)
    np.testing.assert_allclose(
        forecast - path, np.broadcast_to([0.0, 0.09, 0.16], path.shape)
    )


def test_directional_guard_handles_missing_approach_cells():
    frame, _ = example()
    boxes = np.array([[1.25, 0.0, 1.60, 0.25, 0.12], [2.2, 0.0, 2.5, 0.25, 0.12]])
    np.testing.assert_array_equal(planner.guard_edges(boxes, frame), boxes)
    frame.field[1] = 0.0
    estimate = planner.guard_edges(boxes, frame)
    assert estimate[0, 0] == pytest.approx(1.15)
    np.testing.assert_array_equal(estimate[:, 1:], boxes[:, 1:])
    np.testing.assert_array_equal(estimate[1], boxes[1])
    assert not frame.field[1].any()
    assert boxes[0, 0] == 1.25
