from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from terrain_forecast.observer import NumPy
from trajectory_study import trials, planner
from . import experiment


class Fake:
    backend = NumPy

    def __init__(self):
        self.frames = []

    def prepare(self, name, obs):
        self.frames.append(obs.disparity)
        return lambda plan: (planner.paths(plan), None), ""


def test_original_controller_remains_byte_identical_to_tracking_harness():
    c = trials.course(161309, "test", 0)
    old = trials.attempt(c, "height", Fake(), retain=True)
    result = experiment.attempt(c, "original", Fake(), retain=True)
    assert trials.fingerprint(old) == trials.fingerprint(result.physical)
    assert np.array_equal(old.events[0].frame, result.initial_image)
    assert np.array_equal(result.intended, old.target)
    assert result.contact.peak.shape == (410, 11)
    assert result.summary()["original"] == old.metrics()


def test_no_preview_means_no_steering_and_no_credit_for_holding():
    c = trials.course(161309, "test", 2)
    c = replace(c, outages=np.ones_like(c.outages))
    bank = Fake()
    result = experiment.attempt(c, "detour", bank)
    assert not bank.frames
    assert result.proposal.held and result.physical.held_at == 0
    assert not result.physical.trace.commands.any()
    assert not result.summary()["no_contact_success"]
    assert not result.contact.fine.any()
    assert np.max(np.ptp(result.intended, axis=0)) == 0.0


def test_motion_only_controller_never_gets_the_prelocation_image():
    c = trials.course(161309, "test", 1)
    bank = Fake()
    run = experiment.attempt(c, "original", bank, controller="adaptive")
    assert run.initial_image.any()
    assert bank.frames and all(frame is None for frame in bank.frames)
    assert np.array_equal(run.intended[-1], run.physical.target[-1])
