from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from hazard_map import world
from terrain_forecast import preview as grid
from trajectory_study import trials
from . import choice, experiment, surface
from .preflight import Mapper, Recorder
from .test_experiment import Fake


def test_burst_retains_departure_frame_and_history_exactly():
    c = trials.course(161309, "test", 1)
    first = experiment.attempt(c, "original", Fake(), retain=True)
    repeat = experiment.attempt(
        c, "detour", Fake(), mapper=Mapper("fused"), retain=True
    )
    assert not repeat.survey.preview.reason
    np.testing.assert_array_equal(first.initial_image, repeat.initial_image)
    np.testing.assert_array_equal(
        first.physical.trace.qpos[0], repeat.physical.trace.qpos[0]
    )
    assert repeat.survey.contour is None
    with pytest.raises(ValueError):
        experiment.attempt(c, "original", Fake(), mapper=Mapper("fused"))


def test_blanked_burst_can_only_decline():
    c = trials.course(161309, "combined", 9)
    failed = replace(c, outages=np.ones_like(c.outages))
    result = experiment.attempt(failed, "detour", Fake(), mapper=Mapper("fused"))
    assert result.proposal.held
    assert "blank disparity" in result.proposal.reason
    assert not result.physical.trace.commands.any() and not result.physical.events


def test_extra_contours_cannot_expand_sensor_coverage():
    frames, _ = world.render(81371, "dev", 1)
    record = Recorder("case-a")
    for j, frame in enumerate(frames):
        record.capture(j + 1, frame, np.zeros(7))
    rule = dict(method="upper", mm=90, minimum=4, grow="holes")
    info = record.finish(Mapper("tuned", rule=rule), 5)
    assert info.estimated.shape == grid.SHAPE[1:]
    assert not info.preview.reason
    original = surface.survey(info.preview)
    expanded = surface.survey(info.preview, contour=np.ones_like(info.contour))
    np.testing.assert_array_equal(expanded.support, original.support)
    assert expanded.raised.all() and not expanded.distance[48:-48, 48:-48].any()
    with pytest.raises(ValueError):
        surface.survey(info.preview, contour=info.estimated)
    assert record.finish(Mapper("fused"), 5).preview.reason


@pytest.mark.parametrize("fault", ("changed", "moving", "order"))
def test_bad_evidence_cannot_start_a_route(fault):
    frames, _ = world.render(81371, "dev", 1)
    record = Recorder("case-b")
    for j, frame in enumerate(frames):
        feedback = np.zeros(7)
        if j == 2 and fault == "moving":
            feedback[3] = 0.91
        record.capture(j + 1, frame, feedback)
    if fault == "changed":
        record.packets[1] = replace(
            record.packets[1], payload=record.packets[2].payload
        )
    if fault == "order":
        record.index.reverse()
    info = record.finish(Mapper("fused"), 5)
    cmd = choice.resolve(
        "detour",
        trials.course(5877, "test", 1).route,
        np.zeros(3),
        info.preview,
        contour=info.contour,
    )
    assert cmd.held and cmd.reason.startswith("unmatched_stereo")


def test_requires_explicit_mapper_and_consistent_controls():
    for name in ("test", "context", "tuned", "anything"):
        with pytest.raises(ValueError):
            Mapper(name)
    with pytest.raises(ValueError):
        Mapper("fused", threshold=0.4)
