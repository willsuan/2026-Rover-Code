"""Reproduce cropped recording, blind propagation and position-only corrections."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest

from .. import scene
from . import cache, data, observer, prefix
from .test_registration import fixture


@pytest.mark.parametrize("index", [3, 7])
def test_acquire_only_endpoints_and_integrate_command_prefix(index):
    case, i, j = data.draw(data.PILOT, "fit", index)
    sample = data.acquire(case, i, j)
    full, trace = scene.acquire(replace(case, dropped=()))
    for k, t in enumerate((i, j)):
        assert np.array_equal(
            sample["images"][k], np.stack([full.frames[t].left, full.frames[t].right])
        )
    np.testing.assert_allclose(
        sample["truth"],
        scene.relative(trace.pose[None, j * 5 : j * 5 + 1], trace.pose[None, i * 5])[
            0, 0, :2
        ],
    )
    assert np.array_equal(sample["gyro"][: 5 * j + 1], full.gyro[: 5 * j + 1])
    assert np.array_equal(sample["commands"][: 5 * j], full.command[: 5 * j])
    query = cache.observations(sample)
    raw = observer.Tracker(full.start_up, full.frames[0], "prior")
    improved = observer.Tracker(full.start_up, full.frames[0], "context", fixture())
    delta = None
    for n in range(1, j + 2):
        a = (n - 1) * 5
        args = (
            n,
            full.command[a : a + 5],
            full.gyro[a : a + 6],
            None if i < n < j else full.frames[n],
        )
        p = raw.update(*args)
        r = improved.update(*args)
        assert (
            p.prior.motion == r.prior.motion and r.prior.motion.pose.yaw == r.pose.yaw
        )
        if n < j:
            assert p.pose == r.pose and r.adjustment is None and r.exposure is None
        if n == j:
            assert np.array_equal(query.rotations, r.exposure.rotations)
            np.testing.assert_allclose(
                query.prior, r.exposure.prior, rtol=0.0, atol=1e-12
            )
            delta = np.array([r.pose.x - p.pose.x, r.pose.y - p.pose.y])
        if n > j:
            np.testing.assert_allclose(
                delta, [r.pose.x - p.pose.x, r.pose.y - p.pose.y], atol=1e-12
            )
            assert r.adjustment is None
    assert np.linalg.norm(delta) > 1e-8
    with pytest.raises(ValueError):
        prefix.query(
            sample["index"], full.command, full.start_up, full.gyro, sample["images"]
        )


def test_missing_first_and_unrecoverable_gaps_never_issue_correction():
    case, _, _ = data.draw(data.PILOT, "fit", 2)
    full, _ = scene.acquire(replace(case, dropped=()))
    track = observer.Tracker(full.start_up, None, "guarded")
    for n in range(1, 21):
        a = 5 * (n - 1)
        r = track.update(
            n,
            full.command[a : a + 5],
            full.gyro[a : a + 6],
            full.frames[n] if n in (2, 20) else None,
        )
        if n < 20:
            assert r.adjustment is None
        else:
            assert r.adjustment.reason == "out_of_range"
        assert r.prior.motion.pose == r.pose
