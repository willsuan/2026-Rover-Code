from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from corridor_study import choice, panel
from rover_dynamics.run import Rig, Motor
from rover_dynamics.episodes import HISTORY
from rover_replay import local_motion as L
from trajectory_study import trials
from wheel_localization.model import Model

from . import observer as O, simulate as F, archive as A, score


def reader():
    _, w = L._reader()
    return Model(
        "mixed",
        {(k if k.endswith(".bias") else k + ".weight"): v.T for k, v in w.items()},
    )


def fixture():
    c = trials.course(2952, "test", 14)
    plant = Rig(c.ground, Motor(**c.motor))
    for _ in range(HISTORY):
        x = plant.tick(0.0, 0.0)
    initial = x.pose + c.poses[0]
    departure = F.Start(
        choice.resolve("original", c.route, initial, None),
        np.zeros((4, 4), np.uint16),
        initial,
    )
    return c, departure


@pytest.fixture(scope="module")
def runs():
    c, departure = fixture()
    readings = O.noise(2952, 14, F.TICKS)
    return (
        c,
        departure,
        {
            k: F.evaluate(c, departure, "simple", k, None, "check", readings)
            for k in O.ARMS
        },
    )


def logged(trial):
    r = trial.run
    trace = panel.capture(r)
    return dict(summary=r.summary()), dict(
        trace, feedback=trial.decisions.copy(), evidence=trial.evidence.copy()
    )


def test_reconstruct_paired_feedback(runs):
    c, _, records = runs
    net = reader()
    data = []
    for k, t in records.items():
        entry, trace = logged(t)
        error = score.inspect(c, k, entry, trace, net)
        assert error["last_m"] >= 0.0
        assert ("drift_m" in error) == (k != "fix")
        data.append(trace)
    batch = {k: np.stack([v[k] for v in data])[None] for k in data[0]}
    A.validate(batch, 1)
    for k in ("feedback", "evidence", "commands", "peak"):
        x = batch[k].copy()
        x.flat[-1] = np.nan
        with pytest.raises(ValueError):
            A.validate(dict(batch, **{k: x}), 1)


def test_later_pose_fixes_and_encoder_channels_do_not_leak(runs):
    c, departure, records = runs
    poses = c.poses.copy()
    poses[1:] = np.nan
    disabled = replace(c, poses=poses, sensors=np.full_like(c.sensors, np.nan))
    for key in ("queue", "commands", "four"):
        zero, errors = O.noise(2952, 14, F.TICKS)
        hidden = list(set(range(6)) - set(O.selected(O.ARMS[key])))
        zero[:, hidden] -= 5.0
        errors[:, hidden] += 6.0
        t = F.evaluate(disabled, departure, "simple", key, None, "test", (zero, errors))
        assert trials.fingerprint(t.run.physical) == trials.fingerprint(
            records[key].run.physical
        )
        assert not np.array_equal(t.evidence, records[key].evidence)


def test_changed_pose_or_command_gets_rejected(runs):
    c, _, records = runs
    for k in ("fix", "mixed", "queue"):
        for field in ("feedback", "evidence"):
            entry, trace = logged(records[k])
            trace[field][1, 0] += 0.001
            with pytest.raises(ValueError):
                score.inspect(c, k, entry, trace, reader())


def test_different_estimates_actually_change_actions(runs):
    _, _, records = runs
    base = records["average"].run.physical.trace.commands
    for key in ("fix", "commands", "mixed"):
        seq = records[key].run.physical.trace.commands
        np.testing.assert_array_equal(seq[:10], base[:10])
        assert not np.array_equal(seq, base)


def test_clock_and_layout_binding():
    zero, error = O.noise(51, 77, F.TICKS)
    cfg = O.ARMS["rear"]
    cols = O.selected(cfg)
    with pytest.raises(ValueError):
        O.Receiver("test", cfg, [0.0, 0.0, 0.0], zero)
    tracker = O.Receiver("test", cfg, [0.0, 0.0, 0.0], zero[:, cols])
    with pytest.raises(ValueError):
        tracker.submit((0.0, 0.0), error[0])


def test_rotated_origin_on_an_analytic_straight_line():
    raw = np.zeros((8, 9), np.float32)
    raw[:, 2:8] = 5.0
    initial = np.array([0.1, 0.7, np.pi / 2])
    p = score.infer(O.ARMS["average"], raw, initial, None)
    np.testing.assert_allclose(p[0], initial)
    np.testing.assert_allclose(p[:, 0], 0.1)
    np.testing.assert_allclose(p[:, 1], 0.7 + np.arange(9) * 0.07)
