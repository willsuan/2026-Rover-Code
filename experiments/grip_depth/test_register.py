"""Tool frame fitting must handle gaps without fabricating contact pixels."""

from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np

from .active import blunt_end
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

    def test_spectrum_preserves_full_search(self):
        rng = np.random.default_rng(8271)
        rasters = [np.ones((160, 160), np.float32), np.zeros((160, 160), np.float32)]
        for _ in range(50):
            x, y = (
                U * STEP + rng.uniform(-0.10, 0.10),
                -V * STEP + rng.uniform(-0.10, 0.10),
            )
            yaw = rng.uniform(-np.pi, np.pi)
            t, s = (
                x * math.cos(yaw) + y * math.sin(yaw),
                np.abs(x * math.sin(yaw) - y * math.cos(yaw)),
            )
            mask = ((t > -0.175) & (t < 0.115) & (s < 0.014)) | (
                (t > 0.10) & (t < 0.15) & (s < 0.072)
            )
            raw = rng.uniform(0, 0.25, mask.shape)
            raster = np.where(mask, 1 - raw, raw).astype(np.float32)
            rasters.append(raster)
        for raster in rasters:
            expected = align(raster, cached=False)
            actual = align(raster)
            if expected is None:
                self.assertIsNone(actual)
            else:
                np.testing.assert_array_equal(actual[0], expected[0])
                self.assertEqual(actual[1:], expected[1:])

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

    def test_previous_crossbar(self):
        for index in (0, 1):
            for label in ("pick", "crossbar"):
                obs, _ = capture(31194077, label, "dim", index, False, registered=True)
                self.assertIsNotNone(obs.candidate.pixel)
                self.assertEqual(blunt_end(obs.candidate.patch), label == "crossbar")

    def test_width_requires_contiguous_supported_rows(self):
        p = np.zeros((4, 96, 80), np.uint8)
        p[0, 1:22, 56:60] = 200
        self.assertFalse(blunt_end(p))
        p[2, 1:22, 56:60] = 200
        self.assertTrue(blunt_end(p))
        self.assertTrue(blunt_end(p[:, :, ::-1]))
        p[2, 10:14] = 0
        self.assertFalse(blunt_end(p))
        p[:, :, 56:57] = 0
        p[2, 1:22, 57:60] = 200
        self.assertFalse(blunt_end(p))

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
