"""Synthetic observation boundaries, prefix checks and an exact legacy parity test."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from study_io import opencv
from trajectory_study import route, trials
from . import archive, audit, reader, simulate
from .simulate import CLOCK, S


@pytest.fixture(autouse=True)
def single_thread():
    opencv.serial()
    cv2.setRNGSeed(30)


def test_all_readers_support_full_horizon_without_a_new_fix():
    pytest.importorskip("_ground_alignment")
    streams = {
        k: reader.Observer(k, np.array([0.0, 0.0, 1.0]), None) for k in reader.ARMS
    }
    commands = np.full((5, 2), 0.4)
    rates = np.zeros((6, 3))
    rates[:, 2] = 0.035
    for i in range(1, CLOCK):
        sample = {k: v.update(i, commands, rates, None) for k, v in streams.items()}
        assert not any(s.used for s in sample.values())
        for k in reader.SPARSE:
            assert np.array_equal(sample["local"].pose, sample[k].pose)
        for k in ("precision", "targeted", "keyframe"):
            assert np.array_equal(sample["local"].speed, sample[k].speed)
    assert sample["precision"].pose[0] > 2.5
    assert sample["precision"].pose[2] == pytest.approx(0.035 * 8.2)


def test_bad_image_slot_or_discontinuous_gyro_permanently_aborts_a_history():
    up = np.array([0.0, 0.0, 1.0])
    commands = np.zeros((5, 2))
    rates = np.zeros((6, 3))
    sensor = reader.Observer("precision", up, None)
    with pytest.raises(ValueError):
        sensor.update(1, commands, rates, object())
    with pytest.raises(ValueError, match="aborted"):
        sensor.update(1, commands, rates, None)
    sensor = reader.Observer("local", up, None)
    sensor.update(1, commands, rates, None)
    rates[0, 1] = 0.02
    with pytest.raises(ValueError, match="interrupted"):
        sensor.update(2, commands, rates, None)
    with pytest.raises(ValueError):
        reader.Observer("local", up, object())


def test_coarse_latch_may_interrupt_a_completed_plan():
    route_plan = route.Route(2.9, 0.2, 0.04)
    pose = np.zeros((CLOCK, 3))
    motion = np.zeros((CLOCK - 1, 3), "f4")
    commands = np.zeros((S.TICKS, 2))
    # Only the first offer exists. Its first five ticks and two more are issued.
    issued = simulate.policy.decision(
        "identified", route_plan.target(0, pose[0]), np.zeros((0, 2), "f4"), motion[:0]
    )
    commands[:7] = np.repeat(issued.requests[:2], 5, 0)[:7]
    pose[1:] = np.nan
    motion[:] = np.nan
    plans, forecasts = audit.replay(
        route_plan, 7, commands=commands, motion=motion, estimate=pose
    )
    assert len(plans) == len(forecasts) == 1
    assert np.array_equal(plans[0], issued.requests)
    commands[7] = commands[6]
    with pytest.raises(ValueError, match="differ"):
        audit.replay(route_plan, 7, commands=commands, motion=motion, estimate=pose)


def test_origin_error_is_not_drift_or_timed_tracking():
    true = np.zeros((S.TICKS + 1, 3))
    target = np.copy(true)
    target[250, 0] = 1
    obs = np.zeros((CLOCK, 3))
    obs[:, 1] = 2
    obs[51:, 0] = 0.2
    x = dict(estimate=obs, poses=true, intended=target)
    z = audit.pose_diagnostics(x, 12)
    assert z["map_decisions_m"] == 2
    assert z["track_5_m"] == 1
    assert z["pose_5_m"] == z["mean_first_m"] == 0
    assert z["pose_8_2_m"] == pytest.approx(0.2)
    assert z["mean_later_m"] == pytest.approx(0.2)
    assert all(v is None for v in audit.pose_diagnostics(x, 0).values())


def test_prefix_includes_camera_sample_at_first_different_control():
    n = len(reader.ARMS)
    raw = dict(
        commands=np.zeros((n, S.TICKS, 2)),
        pixels=np.zeros((n, CLOCK, 32), "u1"),
        received=np.ones((n, CLOCK), bool),
    )
    for field in ("gyro", "poses", "tilt", "belly", "peak"):
        raw[field] = np.zeros((n, S.TICKS + 1))
    raw["commands"][0, 10] = 1
    raw["pixels"][0, 3] = 1
    archive.paired_prefix(raw)
    raw["pixels"][0, 2] = 1
    with pytest.raises(ValueError, match="image prefix"):
        archive.paired_prefix(raw)


def test_incumbent_matches_original_camera_tracking_fixture():
    for module in ("_ground_alignment", "_stereo_preview", "_corridor_sweep"):
        pytest.importorskip(module)
    case = simulate.scenario(872033, "combined", 0, S.setup(True))
    adapted = simulate.drive(*case, "combined", "incumbent")
    previous = S.drive(*case, "identified")
    assert not adapted.run.proposal.held
    assert adapted.views == previous.views
    assert adapted.run.summary() == previous.run.summary()
    assert trials.fingerprint(adapted.run.physical) == trials.fingerprint(
        previous.run.physical
    )
    for field in ("gyro", "up", "motion", "offers", "predictions"):
        assert np.array_equal(adapted.evidence[field], previous.evidence[field])


def test_declined_pilot_has_no_motion_observer_or_plans():
    for module in ("_stereo_preview", "_corridor_sweep"):
        pytest.importorskip(module)
    case = simulate.scenario(872033, "combined", 8, S.setup(True))
    assert case[2].proposal.reason == "no_clear_option"
    trial = simulate.drive(*case, "combined", "precision")
    assert not trial.evidence["motion"].any() and not trial.evidence["received"].any()
    assert not trial.run.physical.events
    assert trial.run.summary()["first_hold"] == 0
    assert not trial.run.summary()["no_contact_success"]
