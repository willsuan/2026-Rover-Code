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


def test_component_rule_covers_edges_only_with_a_coherent_peak():
    from .preflight import connected

    z = np.zeros(grid.SHAPE[1:], "f4")
    z[4:11, 3:14] = 0.071
    z[6, 9:12] = 0.10
    z[22:26, 21:23] = 0.082
    z[22, 21:23] = 0.11
    z[40, 4] = 0.10
    z[42, 16] = 0.078
    contour = connected(z > 0, z, 0.09)
    assert contour[4:11, 3:14].all() and contour[40, 4]
    assert not contour[22:26, 21:23].any() and not contour[42, 16]
    assert not (contour & (z == 0)).any()
    assert not connected(np.zeros_like(z, bool), np.ones_like(z), 0.09).any()
    with pytest.raises(ValueError):
        connected(z, z, 0.09)
    with pytest.raises(ValueError):
        Mapper("fused", elevation=0.09)


def test_region_callback_has_measurements_and_cannot_override_a_rejected_burst():
    c = trials.course(161309, "combined", 9)

    def bypass(request, pose, evidence, cfg):
        assert pose.shape == (3,) and evidence.preview.reason
        return choice.resolve("original", request, pose, evidence.preview, cfg)

    bad = replace(c, outages=np.ones_like(c.outages))
    with pytest.raises(ValueError, match="missing stereo"):
        experiment.attempt(bad, "region", Fake(), mapper=Mapper("fused"), region=bypass)
    with pytest.raises(ValueError, match="region planner"):
        experiment.attempt(c, "detour", Fake(), mapper=Mapper("fused"), region=bypass)
    with pytest.raises(ValueError, match="region planner"):
        experiment.attempt(c, "region", Fake(), region=bypass)
