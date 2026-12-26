"""A trajectory difference after the first changed request is not a new input."""

from copy import deepcopy

import numpy as np
import pytest

from . import blind


def test_rounding_comparison_stops_before_a_different_request_changes_motion():
    a = dict(
        commands=np.zeros((410, 2)),
        motion=np.zeros((82, 3)),
        poses=np.zeros((411, 3)),
        estimate=np.zeros((83, 3)),
    )
    b = deepcopy(a)
    b["commands"][10, 0] = 0.2
    b["estimate"][2, :2] = [3e-9, 4e-9]
    b["estimate"][3:, 0] = 0.12
    b["motion"][2:, 0] = 0.2
    b["poses"][11:, 0] = 0.03
    result = blind.measure(a, b)
    assert result == pytest.approx((200, 5e-9, 0.03))
    b["motion"][1, 0] = 1e-10
    with pytest.raises(ValueError, match="before"):
        blind.measure(a, b)


def test_all_blind_trajectories_are_accounted_for():
    blind.release(blind.L.HERE, verify=True)
