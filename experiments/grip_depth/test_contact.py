"""Run separately from training tests. No model weights or hardware required."""

import math
import unittest

from .contact import locate, summarize
from .scene import make, calibration, DISTORTIONS


class Contact(unittest.TestCase):
    def test_plane_and_pose(self):
        for seed, style in enumerate(DISTORTIONS):
            _, truth = make(seed, "pick", style)
            rig = calibration(seed, style)
            self.assertAlmostEqual(rig.table_point(truth.center)[2], 0.032)
            center, yaw = locate(rig, truth.center, truth.axis)
            self.assertTrue(0.37 < center[0] < 0.63 and -0.05 < center[1] < 0.22)
            self.assertAlmostEqual(math.cos(yaw), rig.table_direction(truth.axis)[0])
            self.assertTrue(0.026 <= truth.width_m <= 0.034)
            with self.assertRaises(ValueError):
                locate(rig, None, truth.axis)
            with self.assertRaises(ValueError):
                locate(rig, truth.center, (0.0, 0.0, 0.0))

    def test_account_for_abstentions(self):
        result = dict(
            outcome="verified",
            visible_strip=True,
            elapsed_ms=1,
            tracking_rad=0.002,
            carry_clearance_m=0.05,
            final_error_m=0.001,
            reason="",
        )
        failed = dict(outcome="held", reason="dropped")
        rows = [
            dict(
                style="clear",
                accepted=True,
                wrong_tool=False,
                runs=dict(a=failed, b=result),
            ),
            dict(style="clear", accepted=False, wrong_tool=True, runs={}),
        ]
        report = summarize(rows, ("a", "b"))
        self.assertEqual(report["profiles"]["b"]["skipped"], 1)
        self.assertEqual(report["comparisons"]["b"]["mean"], 0.5)
        self.assertEqual(report["wrong_tool"], 1)
