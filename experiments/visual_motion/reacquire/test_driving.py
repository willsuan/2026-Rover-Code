"""Clocked delivery remains separate from perception and from velocity."""

from types import SimpleNamespace
import numpy as np
import pytest

from . import audit, drive, score


def test_delivery_at_receipt_or_two_intervals_after():
    pose = np.array([1.0, 0.1, 0.2])
    delta = drive.rotate_change(np.pi / 2, [0.2, -0.05])
    np.testing.assert_allclose(delta, [0.05, 0.2, 0.0], atol=1e-14)
    target = SimpleNamespace(target=lambda at, p: p)
    normal = audit.TimedGoal(target, 20, delta)
    late = audit.TimedGoal(target, 22, delta)
    for n in (18, 20, 22, 24):
        assert np.array_equal(normal.target(n, pose), pose + (delta if n >= 20 else 0))
        assert np.array_equal(late.target(n, pose), pose + (delta if n >= 22 else 0))
    assert normal.used[10, 1] != late.used[10, 1]
    assert np.array_equal(normal.used[11], late.used[11])
    assert not normal.used[:9].any()
    np.testing.assert_array_equal(pose, [1.0, 0.1, 0.2])


def test_replay_rejects_false_gap():
    row = dict(
        event=None, lost=[], arms={drive.METHOD: dict(summary=dict(declined=False))}
    )
    with pytest.raises(ValueError, match="unexpected return"):
        audit.correction({}, row, dict(endpoints=np.ones(1)), None)
    row["lost"] = [9, 11]
    with pytest.raises(ValueError, match="interrupted"):
        audit.correction({}, row, {}, None)


def test_emitted_does_not_imply_applied():
    row = dict(
        prior_m=0.1,
        corrected_m=0.06,
        used=False,
        applied=True,
        reason="",
        projection="nominal",
    )
    report = score.corrected_values(
        [None, row, dict(row, prior_m=0.01, corrected_m=0.14, used=True)]
    )
    assert report["n"] == 2 and report["used"] == 1 and report["shifted"] == 2
    assert report["new_over80"] == report["removed_over80"] == 1
