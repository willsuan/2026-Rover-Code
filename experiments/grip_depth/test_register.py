"""Tool frame fitting must handle gaps without fabricating contact pixels."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from .contact import locate
from .head_data import capture
from .proposal import U, V, STEP
from .register import align, register


class Registered(unittest.TestCase):
    def test_disconnected_shaft(self):
        x, y = U * STEP - 0.038, -V * STEP + 0.026
        for angle in (0, 5, 10, 45, 93, 131, 177, 270, 359):
            yaw = math.radians(angle)
            t = x * math.cos(yaw) + y * math.sin(yaw)
            s = np.abs(x * math.sin(yaw) - y * math.cos(yaw))
            shaft = (t > -0.175) & (t < 0.115) & (s < 0.014)
            cross = (t > 0.10) & (t < 0.15) & (s < 0.072)
            partial = (shaft | cross) & (np.abs(t + 0.025) > 0.019)
            center, heading, strength = align(partial.astype(np.float32))
            self.assertLess(math.dist(center, (0.038, -0.026, 0.0)), 0.012)
            self.assertLess(abs(math.remainder(heading - yaw, math.tau)), 0.06)
            self.assertGreater(strength, 0.8)

    def test_no_data(self):
        self.assertIsNone(align(np.zeros((160, 160), np.float32)))
        with self.assertRaises(ValueError):
            align(np.full((160, 160), np.nan, np.float32))
        obs, _ = capture(2984, "pick", "clear", 1, False, registered=True)
        with self.assertRaises(ValueError):
            register(obs.image, replace(obs.rig, rotation=-obs.rig.rotation))
        depth = np.full_like(obs.image.depth, np.nan)
        miss = register(replace(obs.image, depth=depth), obs.rig)
        self.assertIsNone(miss.pixel)
        self.assertEqual(miss.quality, "support_plane")

    def test_previous_reversals(self):
        for seed, style in (
            (30262039, "dim"),
            (30272008, "holes"),
            (30292051, "steep"),
        ):
            for index in (0, 1):
                obs, key = capture(seed, "pick", style, index, False, registered=True)
                self.assertIsNotNone(obs.candidate.pixel)
                _, axis = locate(obs.rig, key.center, key.axis)
                _, actual = locate(
                    obs.rig, obs.candidate.point_m, obs.candidate.direction
                )
                self.assertLess(abs(math.remainder(actual - axis, math.tau)), 0.10)
                x, y = obs.candidate.pixel
                self.assertTrue(np.isfinite(obs.image.depth[y, x]))


if __name__ == "__main__":
    unittest.main()
