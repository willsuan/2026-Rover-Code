"""Check renderer to table alignment with no inference or hidden label input."""

from __future__ import annotations
import math
import unittest
from dataclasses import replace
import numpy as np

from .barriers import physical, layout
from .head_data import LOOKS
from .contact import locate
from .guard_trial import simulate, Pick
from .multiview import Reading
from .scene import sequence, make, calibration


class Barriers(unittest.TestCase):
    def test_rotation_and_two_projections(self):
        spec = ((0.020, 0.032, 0.028, 0.020, 0.045),)
        for seed in (572, 900, 64262, 70034):
            _, key = make(seed, "pick", "clear")
            center, yaw = locate(calibration(seed, "clear"), key.center, key.axis)
            (block,) = physical(center, yaw, spec)
            for look in LOOKS:
                rig = calibration(seed, "clear", look=look)
                frames, _ = sequence(seed, "pick", "clear", look=look, barriers=spec)
                point = (
                    rig.rotation
                    @ np.array([block.x - 0.500, block.y - 0.083, block.height])
                    + rig.translation
                )
                x, y = np.rint(79.5 + frames[0].focal * point[:2] / point[2]).astype(
                    int
                )
                values = np.array([v.depth[y, x] for v in frames])
                self.assertLess(abs(float(np.nanmedian(values)) - point[2]), 0.007)

    def test_solid_obstacle_breaks_same_transfer(self):
        try:
            import mujoco

            self.assertIsNotNone(mujoco)
        except ImportError:
            self.skipTest("physics optional")
        _, key = make(572, "pick", "clear")
        center, yaw = locate(calibration(572, "clear"), key.center, key.axis)
        base = Reading(0, center, yaw, 1.0, (80, 80))
        offset = (0.024 * math.cos(yaw), 0.024 * math.sin(yaw), 0)
        pick = Pick(
            base, replace(base, point=tuple(map(float, np.add(center, offset)))), 2.0
        )
        for case in ("empty", "distant", "near", "tall", "pinch"):
            blocks = physical(center, yaw, layout(572, case))
            sim = simulate(572, "clear", key, pick, blocks=blocks)
            if case in ("empty", "distant"):
                self.assertEqual(sim["outcome"], "verified")
                self.assertIsNone(sim["obstacle_hit"])
            else:
                self.assertEqual(sim["reason"], "obstacle_contact")
                self.assertTrue(sim["unintended_contact"])
                self.assertEqual(sim["outcome"], "held")

    def test_bounds(self):
        with self.assertRaises(ValueError):
            physical((0.4, 0, 0.2), 0, ((0.01, 0.03, -0.01, 0.01, 0.01),))
        with self.assertRaises(ValueError):
            layout(9470, "unknown")
        with self.assertRaises(ValueError):
            sequence(9470, "pick", "dim", cover=True, barriers=())


if __name__ == "__main__":
    unittest.main()
