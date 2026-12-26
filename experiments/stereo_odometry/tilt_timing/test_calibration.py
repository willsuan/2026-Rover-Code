"""Known vertical error derivatives and section-safe validation."""

import numpy as np
import pytest

from . import calibration as c, clocks, observer
from .test_clocks import motion


def test_pitch_sensitivity_bound_and_later_effect():
    part = motion(0)
    episode = c.Episode.begin(part, np.eye(3))
    h = 1.0e-5
    values = [c.forecast(episode, observer.Options(0, v)) for v in (0.0, h, -h)]
    actual = (values[1].height - values[2].height) / (2 * h)
    np.testing.assert_allclose(actual, values[0].sensitivity, atol=1e-7)
    first = next(i for i, x in enumerate(episode.packets) if x)
    np.testing.assert_allclose(actual[: first + 2], 0.0)
    parameters = {
        n: {k: np.tile([0.004 * k, -k], (120, 1)) for k in c.LENGTHS}
        for n in clocks.TRAIN
    }
    result = c.pitch(parameters, (22, 8))
    assert 0.0038 < result < 0.004
    parameters[21][10][:, 0] = 900.0
    assert c.pitch(parameters, (22, 8)) == result
    with pytest.raises(ValueError, match="training"):
        c.pitch(parameters, (12,))


def test_restarted_camera_does_not_inherit_an_initial_gauge():
    part = motion(0)
    part = clocks.Segment.build(37, part.stamps, part.increments, part.readings)
    ep = c.Episode.begin(part, np.eye(3))
    assert ep.start > 37 and ep.stamps[0] >= part.readings[5].time_us
    assert all(x.time_us > ep.stamps[0] for packet in ep.packets for x in packet)
    assert (
        c.Episode.begin(
            clocks.Segment.build(37, part.stamps, part.increments, part.readings[:5]),
            np.eye(3),
        )
        is None
    )
    gps = np.zeros((part.start + len(part.stamps), 3))
    gps[ep.start :, 0] = np.arange(len(ep.stamps)) * 0.2
    targets = c.segments(ep, gps)
    assert set(targets) == set(c.LENGTHS)
    assert all(
        np.array_equal(x.truth, np.zeros(len(x.start))) for x in targets.values()
    )


def test_whole_section_validation_requires_two_wins():
    values = {
        str(n): {k: dict(loss=1.0) for k in c.models(0, 0.0)} for n in clocks.TRAIN
    }
    values["22"]["history"]["loss"] = 0.4
    selected = c.select(values)
    assert selected["primary"] == "history" and not selected["qualified"]
    values["8"]["history"]["loss"] = 0.9
    assert c.select(values)["qualified"]
    del values["8"]["clock"]
    with pytest.raises(ValueError, match="incomplete"):
        c.select(values)
