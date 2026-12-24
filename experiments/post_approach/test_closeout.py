"""Minimized replay of the combined case with a false visual completion."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from . import closeout as audit


def test_solver_feed_retains_the_only_nonzero_sample():
    # Seed 849821, combined, region, index 43. Source manifest
    # a0c0a5e0277fb51ad6b39ea8d0c2bb0ad3fdafa3091b188fbdeb225b942730c9
    peak = np.zeros((410, 11))
    peak[285, 4] = 96.94526061186058
    decision = dict(indicated=True, success=False, strike=True, incorrect=True)
    result = dict(
        checks={"wide": dict(expires_ms=10278, reason="")},
        outcome={"wide": decision},
        summary=dict(first_hold=None, impact=dict(first_ms=5708)),
    )
    req = dict(run="combined-capture-849821-43", epoch=1, stop_ms=10200, marker=6)
    row = dict(index=43, arms=dict(region=result), scene=dict(request=req))
    report = audit.evaluate(row, "region", peak)
    assert report["missed_by_slow"] and report["reason"] == "route_event"
    assert report["incorrect"] and not report["remaining"]
    peak[285, 4] = 0
    with pytest.raises(ValueError, match="route and terminal"):
        audit.evaluate(row, "region", peak)


def test_coverage_is_measured_in_taps():
    signals = np.zeros((4, 11))
    signals[0, [1, 3, 7]] = 2.0
    signals[1, 10] = 1.0
    signals[2, [0, 10]] = 1.001
    np.testing.assert_array_equal(audit.encode(signals), [138, 0, 1025, 0])
    for error in (-1.0, np.inf, np.nan):
        signals[1, 4] = error
        with pytest.raises(ValueError):
            audit.encode(signals)
    with pytest.raises(ValueError):
        audit.encode(np.zeros((4, 1)))


def test_missing_history_cannot_confirm():
    key = audit.p.Trip("test", 1, 1, "solver-2ms", 0, 140, 5)
    camera = dict(expires_ms=218, reason="")
    yes = audit.review(key, [0] * 7, camera, False)
    assert yes.current(key, 166)
    for slot in range(1, 8):
        result = audit.review(key, [0] * 7, camera, False, missing=slot)
        assert not result.current(key, 166)
