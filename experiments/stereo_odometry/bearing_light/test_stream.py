"""Nonoverlap, missing image and bounded retry checks without a native module."""

import numpy as np
import pytest

from ..distant import angles
from ..distant.test_observations import displacement
from . import stream


def driver(monkeypatch, ok):
    def mock(anchors, pair, mode, cache):
        attempts = []
        for a in anchors:
            attempts.append((a.pair, pair))
            if (a.pair, pair) in ok:
                return stream.Result(
                    angles.Update("accepted", np.array([0.0, 0.0001, 0.0])),
                    tuple(attempts),
                )
        return stream.Result(angles.Update("weak"), tuple(attempts))

    monkeypatch.setattr(stream, "measure", mock)
    return stream.Reader("bridge")


def test_a_success_prevents_overlap_and_keeps_the_translation(monkeypatch):
    reader = driver(monkeypatch, {(0, 12), (12, 16)})
    events = []
    for i in range(17):
        step = displacement() if i else None
        out, event = reader.step(100_000 * i, i, step)
        if event is not None:
            events.append(event.attempts)
            np.testing.assert_array_equal(out[:3, 3], step[:3, 3])
            assert (out is step) == (i < 12)
    assert events == [((0, 4),), ((0, 8), (4, 8)), ((0, 12),), ((12, 16),)]


def test_retry_budget_and_resets(monkeypatch):
    reader = driver(monkeypatch, set())
    records = []
    for i in range(23):
        out, event = reader.step(
            i * 100_000, i, None if i in (0, 18) else displacement()
        )
        if event is not None:
            records.append(event.attempts)
    assert records[-2] == ((4, 16), (8, 16), (12, 16))
    assert records[-1] == ((18, 22),)
    assert max(map(len, records)) == 3
    with pytest.raises(ValueError, match="clock"):
        reader.step(100_000, None, None)
    with pytest.raises(ValueError, match="aborted"):
        reader.step(2_300_000, None, None)


def test_missing_or_unphysical_motion():
    reader = stream.Reader("native")
    reader.step(0, None, None)
    with pytest.raises(ValueError, match="invalid visual"):
        reader.step(100_000, object(), displacement())
    with pytest.raises(ValueError, match="unknown"):
        stream.Reader("unknown")
