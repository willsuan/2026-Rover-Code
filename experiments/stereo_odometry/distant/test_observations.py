"""Generated stereo checks for clocks, restart behavior, receipts and prefix invariance."""

from copy import deepcopy
import hashlib

import numpy as np
import pytest

from ..exposure_transfer import reader
from . import observations
from .test_support import pair, texture


def displacement(d=0.4):
    delta = np.eye(4)
    delta[2, 3] = d
    return delta


def test_stream_reset_preserves_causality_and_refuses_a_clock_break():
    view = pair(texture(), 0)
    sensor = observations.Window()
    assert sensor.update(0, view, None) is None
    assert sensor.update(100_000, view, displacement()) is None
    assert sensor.update(200_000, None, None) is None
    assert sensor.update(300_000, view, None) is None
    for i in (4, 5, 6):
        assert sensor.update(i * 100_000, view, displacement()) is None
    start, end, pose, tracks, _, _ = sensor.update(700_000, view, displacement())
    assert (start, end) == (3, 7) and len(tracks) > 50
    np.testing.assert_array_equal(pose, displacement(1.6))
    with pytest.raises(ValueError, match="impossible"):
        sensor.update(4_000_000, view, displacement())
    with pytest.raises(ValueError, match="aborted"):
        sensor.update(4_100_000, view, None)
    seed = observations.Window()
    seed.update(0, view, None)
    with pytest.raises(ValueError, match="clock"):
        seed.update(0, view, None)


def test_recording_matches_original_conditioning_and_input_identities():
    original = pair(texture(), 0)
    views = [(i, i * 100_000, original) for i in range(6)]
    state = reader.Conditioner("adaptive").prepare(original)[1]
    rows = [
        dict(
            frame=i,
            stamp_us=stamp,
            accepted=i > 0,
            transform=displacement().tolist() if i else None,
        )
        for i, stamp, _ in views
    ]
    key = hashlib.sha256()
    for _, _, view in views:
        key.update(view.left.tobytes())
        key.update(view.right.tobytes())
    baseline = dict(
        states=[state] * len(rows), observations=rows, received=key.hexdigest()
    )
    events, _ = observations.capture_events(baseline, views)
    observations.validate(rows, events)
    assert len(events) == 1
    bad = deepcopy(events)
    bad[0]["pose"][1][3] += 0.1
    with pytest.raises(ValueError, match="angular interval"):
        observations.validate(rows, bad)
    with pytest.raises(ValueError, match="different received"):
        observations.capture_events(dict(baseline, received="other"), views)
    with pytest.raises(ValueError, match="conditioning"):
        observations.capture_events(
            dict(baseline, states=["absent"] * len(rows)), views
        )


def test_invalid_track_shape_or_transform():
    assert len(observations.unpack([])) == 0
    with pytest.raises(ValueError):
        observations.unpack([[1, 2, 3]])
    with pytest.raises(ValueError):
        observations.unpack([[1, 2, 3, 4, 5, np.nan]])
    assert not observations.valid_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
    assert not observations.valid_transform(displacement(2.0))
