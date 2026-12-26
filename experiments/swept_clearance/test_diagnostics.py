"""Calibration labels and motion alignment cannot remove failed approaches."""

import numpy as np
import pytest

from . import diagnostics


def test_edge_errors_keep_fixed_matches_and_distinguish_inward_faces():
    target = np.array([1.2, 0.1, 1.5, 0.5, 0.13])
    near = target + [0.01, 0.0, 0.01, 0.0, -0.01]
    farther = target + 0.05
    guard = target + [-0.10, 0.0, 0.0, 0.0, 0.01]
    rows = diagnostics.edge_errors(
        [farther, near], [target], [farther, target], [farther, guard]
    )
    assert len(rows) == 1
    stats = diagnostics.summarize_edges(rows)
    np.testing.assert_allclose(
        stats["raw"]["p95_inward_m"], [0.01, 0, 0, 0, 0.01], atol=1e-12
    )
    np.testing.assert_allclose(stats["fitted"]["mean_absolute_m"], 0, atol=1e-12)
    np.testing.assert_allclose(stats["guarded"]["p95_inward_m"], 0, atol=1e-12)
    assert diagnostics.summarize_edges([]) is None


def test_first_crossing_ignores_unreached_tail_and_handles_backtracking():
    actual = np.array(
        [[0, 0, 0], [0.4, 0.04, 0.04], [0.1, 0.1, 0.1], [0.8, 0.17, 0.17]]
    )
    nominal = np.zeros((4, 3))
    nominal[:, 0] = [-0.01, 0.2, 0.7, 1.0]
    predicted = nominal.copy()
    predicted[:, 1:] = np.array([99, 0.02, 0.16, 99])[:, None]
    counts, errors = diagnostics.motion_errors(nominal, predicted, actual)
    assert counts == (3, 2)
    np.testing.assert_allclose(errors, [[0.09, 0.09], [0.0, 0.0]], atol=1e-12)
    assert diagnostics.summarize_motion([errors])["improved"] == [1, 1]
    counts, errors = diagnostics.motion_errors(nominal, predicted, actual[:1])
    assert counts == (3, 0) and errors is None


def test_heading_error_uses_short_arc_and_common_origin():
    actual = np.array([[0, 0, 0], [1, 0, np.pi + 0.02]])
    nominal = np.array([[1, 0, -np.pi]])
    predicted = nominal + [0, 0, 0.02]
    _, errors = diagnostics.motion_errors(nominal, predicted, actual)
    np.testing.assert_allclose(errors, [[0, 0.02], [0, 0]], atol=1e-12)
    with pytest.raises(ValueError, match="parked frame"):
        diagnostics.motion_errors(nominal, predicted, actual + 1)
