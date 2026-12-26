"""The synthetic adjacent reader makes the clock and every translation explicit."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from rover_replay.geometry import Pose
from stereo_quality.data import Images
from study_io import opencv

from . import sensor as S


class Adjacent:
    """A known 0.2 m/s prior with no yaw and perfectly visible adjacent pairs."""

    def __init__(self, layout, method, mount, up, first, model):
        assert layout == "none"
        self.seen = first is not None

    def update(self, i, commands, encoders, rates, frame):
        assert encoders is None
        supported = self.seen and frame is not None
        self.seen = frame is not None
        reading = SimpleNamespace(
            missing=not supported,
            pose=Pose(0.02 * i, 0.0, 0.0),
            block=i,
            velocity=(0.2, 0.0),
            yaw_rate=0.0,
        )
        return SimpleNamespace(
            motion=reading, summary=np.array([*commands.mean(0), 0.0], "f4")
        )


@pytest.fixture
def trial(monkeypatch):
    opencv.serial()
    cv2.setRNGSeed(30)
    monkeypatch.setattr(S.online, "Track", Adjacent)
    camera = S.profile.load()[1].calibration
    pair = Images(camera, np.zeros(camera.shape, "u1"), np.zeros(camera.shape, "u1"))

    def run(arm, *, absent=range(12, 20), hold=40, n=24):
        up = np.array([0.0, 0.0, 1.0])
        commands = np.full((5, 2), 0.23)
        rates = np.zeros((6, 3))
        track = S.Track(arm, up, pair if 0 not in absent else None)
        rows = [
            track.update(
                i, commands, rates, pair if i not in absent else None, i < hold
            )
            for i in range(1, n + 1)
        ]
        return rows, track

    return run


def test_return_removes_the_accumulated_prediction_error_only_once(trial, monkeypatch):
    seen = []

    def measure(e):
        e.check()
        seen.append(e.blocks)
        return "A", np.array([0.025, -0.010])

    monkeypatch.setattr(S, "measure", measure)
    hybrid, _ = trial("hybrid")
    speed, _ = trial("forecast")
    prior, _ = trial("incumbent")
    assert seen == [9]
    assert [i + 1 for i, x in enumerate(hybrid) if x.forecast] == list(range(12, 21))
    assert not hybrid[19].supported and hybrid[20].supported
    for i, (x, y, z) in enumerate(zip(hybrid, speed, prior, strict=True)):
        assert np.array_equal(x.speed, y.speed) and np.array_equal(x.native, z.speed)
        if i < 19:
            assert np.array_equal(x.pose, y.pose)
        else:
            assert x.pose - z.pose == pytest.approx([0.025, -0.010, 0])
        assert (x.code == "A") == (i == 19)
    assert hybrid[19].applied[0] == pytest.approx(0.425 - speed[19].pose[0])


def test_rejected_correction_leaves_the_forecast_alone(trial, monkeypatch):
    monkeypatch.setattr(S, "measure", lambda e: ("W", np.zeros(2)))
    actual, _ = trial("hybrid")
    alternative, _ = trial("forecast")
    assert actual[19].code == "W"
    for a, b in zip(actual, alternative, strict=True):
        assert np.array_equal(a.pose, b.pose) and not a.applied.any()


def test_no_prediction_or_match_without_an_anchor_and_no_stale_updates(
    trial, monkeypatch
):
    monkeypatch.setattr(
        S, "measure", lambda e: pytest.fail("stale or unsupported recovery")
    )
    blind, _ = trial("hybrid", absent=range(20))
    assert not any(x.forecast or x.code != "." for x in blind)
    values, _ = trial("hybrid", absent=range(12, 26), n=30)
    assert [i + 1 for i, x in enumerate(values) if x.forecast] == list(range(12, 21))
    assert values[25].code == "X" and values[26].supported
    assert np.array_equal(values[20].speed, values[20].native)


def test_inhibition_ends_forecasts_and_cannot_be_reversed(trial, monkeypatch):
    monkeypatch.setattr(
        S, "measure", lambda e: pytest.fail("attempted an inhibited match")
    )
    values, track = trial("hybrid", hold=15)
    assert [i + 1 for i, x in enumerate(values) if x.forecast] == [12, 13, 14]
    assert values[19].code == "H" and not values[19].applied.any()
    with pytest.raises(ValueError, match="reactivated"):
        track.update(25, None, None, None, True)
    with pytest.raises(ValueError, match="aborted"):
        track.update(25, None, None, None, False)


def test_heavy_loss_cannot_replace_a_live_estimate_with_constant_speed(trial):
    values, _ = trial("forecast", absent=[2, 3, 4, 12])
    assert values[12].code == "N" and not any(x.forecast for x in values)


def test_the_translation_bound_is_relative_to_the_current_estimate(monkeypatch):
    action = SimpleNamespace(adjustment=True, exposure=SimpleNamespace(blocks=9))
    monkeypatch.setattr(S, "measure", lambda e: ("A", np.array([0.1, 0.0])))
    code, unrotated, used = S.apply(
        "refine", 9, action, np.pi / 2, np.array([0.0, -0.1])
    )
    assert code == "C"
    assert unrotated == pytest.approx([0.1, 0.0])
    assert used == pytest.approx([0.0, 0.16])


def test_recovery_requires_coarse_margin_and_a_reliable_independent_fit(monkeypatch):
    event = SimpleNamespace(
        check=lambda: None,
        blocks=9,
        prior=np.zeros(2),
        pixels=(None, None),
        rotations=None,
    )
    peak = SimpleNamespace(both=SimpleNamespace(shift=np.array([0.1, 0.0])))
    monkeypatch.setattr(S.accelerated, "projection", lambda e: ("nominal", None))
    monkeypatch.setattr(S.metric, "grids", lambda e, mount: None)
    monkeypatch.setattr(S.spectrum, "match", lambda _: peak)
    monkeypatch.setattr(S.features, "accepted", lambda _: False)
    assert S.measure(event)[0] == "W"
    monkeypatch.setattr(S.features, "accepted", lambda _: True)
    monkeypatch.setattr(S.direct, "images", lambda _: None)
    fit = SimpleNamespace(evidence=None, displacement=np.array([0.14, 0]))
    monkeypatch.setattr(S.direct, "align", lambda *a, **kw: fit)
    monkeypatch.setattr(S.fusion, "reliable", lambda _: False)
    assert S.measure(event)[0] == "U"
    monkeypatch.setattr(S.fusion, "reliable", lambda _: True)
    assert S.measure(event)[0] == "D"
    fit.displacement = np.array([0.12, 0])
    assert S.measure(event)[0] == "A"
