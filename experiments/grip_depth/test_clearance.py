"""Check support, occupied space and unknown corridors independently of truth."""

from __future__ import annotations

import math
import unittest
import numpy as np

from .barriers import layout
from .clearance import check, cloud
from .contact import locate
from .head_data import capture
from .multiview import Reading
from .scene import make, calibration


class ClearanceTests(unittest.TestCase):
    def test_require_both_sides_and_empty_space_up_to_bridge(self):
        a, b = np.meshgrid(
            np.arange(-0.030, 0.031, 0.003), np.arange(-0.060, 0.061, 0.003)
        )
        table = np.stack((a.ravel(), b.ravel(), np.zeros(a.size)), axis=1)
        center = Reading(0, (0.500, 0.083, 0.276), 0.0, 2.0, (80, 80))
        self.assertEqual(check(table, center).outcome, "clear")
        partial = table[table[:, 1] > 0]
        self.assertEqual(check(partial, center).outcome, "unobserved")
        self.assertEqual(check(partial[:0], center).outcome, "unobserved")
        for y, h in ((0.030, 0.017), (-0.028, 0.026), (0.0, 0.054)):
            raised = table.copy()
            raised[
                (np.abs(raised[:, 0]) < 0.009) & (np.abs(raised[:, 1] - y) < 0.006), 2
            ] = h
            self.assertEqual(check(raised, center).outcome, "blocked")

    def test_observed_solid_sweep(self):
        for seed in (572, 900):
            _, truth = make(seed, "pick", "clear")
            pos, yaw = locate(calibration(seed, "clear"), truth.center, truth.axis)
            tip = pos[0] + 0.024 * math.cos(yaw), pos[1] + 0.024 * math.sin(yaw), pos[2]
            r = Reading(0, tip, yaw, 2.0, (80, 80))
            for case in ("empty", "near", "pinch", "tall", "distant"):
                pair = [
                    capture(
                        seed,
                        "pick",
                        "clear",
                        k,
                        False,
                        registered=True,
                        barriers=layout(seed, case),
                    )[0]
                    for k in (0, 1)
                ]
                status = check(cloud(pair), r).outcome
                self.assertEqual(
                    status, "clear" if case in ("empty", "distant") else "blocked"
                )


if __name__ == "__main__":
    unittest.main()
