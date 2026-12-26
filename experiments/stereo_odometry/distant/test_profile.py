"""Coarse travel bins and public table consistency."""

from pathlib import Path

import numpy as np
import pytest

from . import check, profile
from .test_observations import displacement


def test_short_tail_and_disconnected_histories():
    gps = np.zeros((577, 3))
    gps[:, 2] = 0.1 * np.arange(len(gps))
    labels, edges = profile.bins(gps)
    np.testing.assert_allclose(edges, [0, 25, 57.6])
    assert labels[249] == 0 and labels[250] == 1 and labels[-1] == 1
    rows = [dict(accepted=False, transform=None)]
    for i in range(576):
        rows.append(dict(accepted=True, transform=displacement(0.1).tolist()))
    error = profile.errors(rows, np.eye(3), gps)
    np.testing.assert_array_equal(error, 0.0)
    with pytest.raises(ValueError, match="complete"):
        profile.errors([*rows[:-1], rows[0]], np.eye(3), gps)
    with pytest.raises(ValueError, match="insufficient"):
        profile.bins(gps[:200])


def test_tables_alone_recover_thresholds_and_identify_inconsistent_rows():
    folder = Path(__file__).parent
    rows = check.read(folder)
    scores = check.selection(rows)
    assert scores["joint"] == pytest.approx(0.64697, abs=0.00001)
    check.profile(rows, folder)
    for n in check.EVAL:
        check.comparison(rows, n)
    broken = rows["eval", "12", "glare", "joint", "factory"]
    broken["rms_xy_m"] = "77"
    with pytest.raises(ValueError, match="guard"):
        check.comparison(rows, "12")
    with pytest.raises(ValueError, match="RMS"):
        check.profile(rows, folder)
