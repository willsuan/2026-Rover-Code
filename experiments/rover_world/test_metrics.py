import numpy as np
import pytest

from .metrics import errors, macro, paired, summary
from .test_kinematics import fixture


def test_score_wraps_whole_turns_only_at_evaluation():
    d = fixture()
    pred = d.path[:, 1:].copy()
    pred[:, -1] += [0.3, 0.4, 2 * np.pi - 0.1]
    values = errors(d, pred)
    assert np.allclose(values, [0.5, 0.1])
    r = summary(values)
    assert np.isclose(r["position_m"]["mean"], 0.5)
    pred[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        errors(d, pred)


def test_paired_group_bootstrap_weights_recordings_equally():
    a = {"short": np.ones((15, 2)), "long": np.full((60, 2), 3.0)}
    b = {k: np.full_like(v, 1.5) for k, v in a.items()}
    assert macro(a) == dict(position_m=2, yaw_rad=2)
    r = paired(a, b, samples=300)
    assert r["percentile_95"]["position_m"] == [-0.5, -0.5]
    assert r["candidate_minus_reference"]["yaw_rad"] == -0.5
    with pytest.raises(ValueError):
        paired(a, {"short": b["short"]})
    with pytest.raises(ValueError):
        paired(a, dict(b, short=b["short"][:-1]))
