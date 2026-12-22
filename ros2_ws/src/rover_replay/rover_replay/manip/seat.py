"""Estimate change in carried height from two stationary lift-pose windows."""

from __future__ import annotations
import statistics
from ..records import finite, natural


def correction(frames, start, end, *, profile="seat-2"):
    """Compare observed clearance at the same commanded arm configuration.

    The two windows bracket the stationary arm hold on a level deck.
    The delivery stand and observed deck datum must agree. No hidden load
    pose, surface penetration or evaluator contact enters the correction.
    """
    if natural(end) - natural(start) < 200:
        raise ValueError("seat_clock")

    def height(at, depart):
        rows = [f for f in frames if at - 100 <= f["ms"] <= at]
        if not 5 <= len(rows) <= 7 or rows[-1]["ms"] != at or rows[0]["ms"] > at - 75:
            raise ValueError("seat_samples")
        values = []
        prev = None
        for f in rows:
            x = f["observation"]
            if (
                f["action"] not in (("retain", "depart") if depart else ("travel",))
                or (prev is not None and not 10 <= f["ms"] - prev <= 30)
                or x["stamp"]["ms"] != f["ms"]
                or x["stamp"]["epoch"] != 1
                or not all(
                    x[k] is True for k in ("left", "right", "referenced", "video")
                )
                or x["open"] is not False
                or not finite(x["bottom_m"], x["drift_m"], x["speed_m_s"])
                or not 0.040 <= x["bottom_m"] <= 0.140
                or not 0 <= x["speed_m_s"] <= 0.012
                or not 0 <= x["drift_m"] <= 0.008
            ):
                raise ValueError("seat_feedback")
            values.append(x["bottom_m"])
            prev = f["ms"]
        if max(values) - min(values) > 0.0015:
            raise ValueError("seat_unstable")
        return statistics.median(values)

    before = height(start, True)
    after = height(end, False)
    delta = before - after
    if not -0.002 <= delta <= 0.009:
        raise ValueError("seat_offset")
    if profile == "seat-1":  # Legacy replay of the initial compliance experiment.
        return max(0.0, min(0.0075, delta - 0.001))
    if profile != "seat-2":
        raise ValueError("seat_profile")
    # Leave room for slight tilt in the compliant jaws. This residual
    # must be checked against the modeled deck reaction and tracking limits.
    return max(0.0, min(0.0055, delta - 0.003))
