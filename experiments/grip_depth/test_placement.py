"""Placement screening must include the distant head and the moving fingers."""

import unittest
import numpy as np

from .placement import search
from .guard_trial import Pick
from .multiview import Reading


class LandingTest(unittest.TestCase):
    def setUp(self):
        r = Reading(0, (0.500, 0.083, 0.276), 0.0, 2.0, (80, 80))
        self.pick = Pick(r, r, 2.0)
        self.dest = (0.49, -0.126, 0.276)

    def test_prefer_zero_on_surveyed_mat(self):
        points = np.zeros((50, 3))
        result = search(points, self.pick, self.dest)
        self.assertTrue(result.allowed)
        self.assertEqual(result.offset_m, (0.0, 0.0))

    def test_consider_head_and_jaws(self):
        for x, y in ((0.197, 0.068), (0.0, 0.040), (-0.060, 0.0)):
            points = np.tile([-0.010 + x, -0.209 + y, 0.027], (8, 1))
            self.assertFalse(search(points, self.pick, self.dest).allowed)

    def test_small_shift_in_bounds(self):
        points = np.tile([-0.010, -0.209 + 0.065, 0.027], (8, 1))
        result = search(points, self.pick, self.dest)
        self.assertTrue(result.allowed)
        self.assertLessEqual(np.linalg.norm(result.offset_m), 0.020001)
        self.assertGreater(result.tested, 1)
