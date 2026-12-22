"""Symmetric effort trim for the simulated pair of 1,200 N/m slide servos.

The two reported motor forces are not contact forces. No real actuator,
force rating, current conversion or drive mode is implied by this model.
"""

from __future__ import annotations
from ..records import finite, natural


class JawLoop:
    """Bounded, rate-limited adjustment after two-pad contact is witnessed."""

    def __init__(self, effort_n):
        if not finite(effort_n) or not 6.0 <= effort_n <= 10.0:
            raise ValueError("effort_fixture")
        self.goal = effort_n
        self.trim = 0.0
        self.peak = 0.0
        self.last = None
        self.held = False
        self.releasing = False

    def update(self, ms, left_n, right_n, *, contact, release=False):
        natural(ms)
        if self.held or self.releasing:
            raise ValueError("trim_inactive")
        if (
            not finite(left_n, right_n)
            or self.last is not None
            and not 10 <= ms - self.last <= 30
            or contact is not True
            or max(abs(left_n), abs(right_n)) > 13.0
        ):
            self.held = True
            raise ValueError("trim_feedback")
        self.last = ms
        if release:
            self.releasing = True
            return self.trim
        # Trim both position references equally. Avoid chasing one pad
        # against the other in response to an unbalanced payload.
        error = self.goal - (left_n + right_n) * 0.5
        step = max(-0.00095, min(0.00095, 0.60 * error / 1200.0))
        self.trim = max(-0.002, min(0.0045, self.trim + step))
        self.peak = max(self.peak, abs(self.trim))
        return self.trim

    def request(self, nominal, closed):
        if (
            self.held
            or not finite(nominal, closed)
            or not (-1e-12 <= nominal <= closed + 1e-12 and 0 < closed <= 0.026)
        ):
            raise ValueError("trim_request")
        return max(0.0, min(nominal, closed)) * (1 + self.trim / closed)
