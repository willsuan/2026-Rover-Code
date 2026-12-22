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


class MultiView(unittest.TestCase):
    def test_same_scene_known_views(self):
        import numpy as np

        for seed, style in enumerate(DISTORTIONS):
            poses = []
            pixels = []
            widths = []
            for k in range(3):
                view, truth = make(seed + 97, "pick", style, k)
                pos, yaw = locate(
                    calibration(seed + 97, style, k), truth.center, truth.axis
                )
                poses.append((*pos, yaw))
                widths.append(truth.width_m)
                pixels.append(view.rgb.tobytes())
            self.assertTrue(np.allclose(poses, poses[0], atol=1.0e-10))
            self.assertEqual(len(set(widths)), 1)
            self.assertEqual(len(set(pixels)), 3)
        with self.assertRaises(ValueError):
            make(97, "pick", "dim", 3)

    def test_refuse_conflicting_or_missing_revisits(self):
        from dataclasses import replace
        from .multiview import Reading, choose

        a = Reading(0, (0.46, 0.07, 0.276), -math.pi + 0.02, 17.0, (77, 89))
        b = replace(a, angle=math.pi - 0.03, index=1, score=18.0)
        c = replace(a, index=2, point=(0.46, -0.07, 0.276), score=20.0)
        self.assertEqual(choose((a, b, c), "two"), b)
        self.assertEqual(choose((None, b, c), "revisit"), b)
        self.assertIsNone(choose((a, None, c), "best"))
        self.assertIsNone(choose((None, None, c), "two"))
        self.assertIsNone(choose((None, None, None), "best"))


class Balance(unittest.TestCase):
    def test_new_point_must_be_observed(self):
        import dataclasses
        import numpy as np
        from .balance import offset_reading
        from .multiview import Reading
        from .center import recenter
        from .proposal import propose

        view, truth = make(73480, "pick", "clear")
        rig = calibration(73480, "clear")
        p = propose(view)
        c = recenter(view, p)
        xyz, angle = locate(rig, c.point_m, p.direction)
        old = Reading(0, xyz, angle, 18.0, c.pixel)
        found = offset_reading(view, rig, old, 0.024)
        self.assertIsNotNone(found)
        self.assertTrue(truth.hit(found.pixel))
        self.assertGreater(math.dist(old.point, found.point), 0.010)
        self.assertLess(math.dist(old.point, found.point), 0.035)
        self.assertIsNone(offset_reading(view, rig, old, 0.05))
        missing = dataclasses.replace(view, depth=np.full_like(view.depth, np.nan))
        self.assertIsNone(offset_reading(missing, rig, old, 0.024))


class SurfaceStudy(unittest.TestCase):
    def test_guard_labels_never_enter_the_crop(self):
        import numpy as np
        from .surface import crop, training_example, N

        seed = 73480
        job = seed, "clear", 0, False
        x, mask, info = training_example(job)
        view, truth = make(seed, "pick", "clear")
        from .proposal import propose
        from .center import recenter

        center = recenter(view, propose(view))
        self.assertEqual(x.shape, (6, N, N))
        self.assertTrue(
            np.array_equal(crop(view, calibration(seed, "clear"), center.pixel), x)
        )
        self.assertEqual(truth.hit(center.pixel), bool(mask[N // 2, N // 2]))
        self.assertEqual(info[0], seed)
        with self.assertRaises(ValueError):
            crop(view, calibration(seed, "clear"), (1, 3))

    def test_splits_are_disjoint(self):
        from .surface import SPLITS, schedule

        seen = set()
        for split in SPLITS:
            keys = [x[0] for x in schedule(split)]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertFalse(set(keys) & seen)
            seen.update(keys)

    def test_off_strip_transfer_does_not_count(self):
        from .guard_trial import report

        bad = dict(
            wrong_tool=False,
            accepted=True,
            visible=False,
            simulation=dict(outcome="verified", reason=""),
        )
        good = dict(
            wrong_tool=False,
            accepted=True,
            visible=True,
            simulation=dict(
                outcome="verified", reason="", peak_roll_nm=0.1, final_error_m=0.01
            ),
        )
        result = report([dict(style="glare", baseline=bad, guard=good)], True)
        self.assertEqual(result["gains"], 1)
        self.assertEqual(result["results"]["baseline"]["valid"], 0)
        self.assertEqual(result["results"]["baseline"]["off_strip_completed"], 1)
