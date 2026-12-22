"""Require temporal support and independent, direct visibility."""

from dataclasses import replace
import unittest
import math

import numpy as np

from rover_replay.clock import Stamp
from .burst import Exposure, fuse
from .head_data import TRAIN_TOOLS, HELD_TOOLS, schedule, extract, capture
from .head_observer import score
from .scene import View, make, calibration, Look, sequence


def samples():
    return tuple(
        Exposure(
            Stamp(11, 20 * i, 1),
            i + 1,
            "v2",
            True,
            View(
                np.zeros((160, 160, 3), np.uint8), np.full((160, 160), 0.7, np.float32)
            ),
        )
        for i in range(5)
    )


class Temporal(unittest.TestCase):
    def test_missing_and_outlying_depth(self):
        frames = samples()
        for frame in frames[:3]:
            frame.image.depth[0, 0] = np.nan
        for frame in frames[-2:]:
            frame.image.depth[1, 0] = np.nan
        frames[4].image.depth[2, 0] = 2.19
        view = fuse(frames, 90, 11, "v2")
        self.assertTrue(np.isnan(view.depth[:2, 0]).all())
        self.assertAlmostEqual(float(view.depth[2, 0]), 0.7, places=6)
        self.assertTrue(np.isnan(frames[0].image.depth[0, 0]))
        self.assertEqual(view.depth.dtype, np.float32)

    def test_order_settling_and_identity(self):
        frames = samples()
        for changed in (
            {"sequence": 7},
            {"stationary": False},
            {"stamp": Stamp(2, 80)},
            {"stamp": Stamp(11, 90)},
            {"stamp": Stamp(11, 35)},
            {"calibration": "old"},
        ):
            with self.assertRaises(ValueError):
                fuse((*frames[:-1], replace(frames[-1], **changed)), 89, 11, "v2")
        for batch, when in (
            (frames, 130),
            (frames[:2], 50),
            (frames[::-1], 90),
            (frames[::2], 90),
        ):
            with self.assertRaises(ValueError):
                fuse(batch, when, 11, "v2")
        frames[2].image.rgb[30:38, 44:53] = 120
        with self.assertRaisesRegex(ValueError, "scene_changed"):
            fuse(frames, 90, 11, "v2")

    def test_capture_series_preserves_optical_geometry(self):
        look = Look(0.63, 0.17, 0.9)
        frames, key = sequence(72, "pick", "dim", look=look)
        held = calibration(72, "dim", look=look).table_point(key.center)
        first = calibration(72, "dim").table_point(make(72, "pick", "dim")[1].center)
        np.testing.assert_allclose(held, first, atol=1e-12)
        for i, frame in enumerate(frames):
            single, truth = make(72, "pick", "dim", look=look, sample=i)
            np.testing.assert_array_equal(frame.depth, single.depth)
            np.testing.assert_array_equal(frame.rgb, single.rgb)
            np.testing.assert_array_equal(key.grip, truth.grip)
        self.assertFalse(np.array_equal(frames[0].rgb, frames[1].rgb))
        with self.assertRaises(ValueError):
            calibration(72, "dim", 1, look=look)
        with self.assertRaises(ValueError):
            Look(0.63, math.nan, 0.2)

    def test_partition_and_pairing(self):
        self.assertFalse(set(TRAIN_TOOLS) & set(HELD_TOOLS))
        seen = set()
        for split in ("fit", "tune", "validation"):
            jobs = schedule(split, 8)
            seeds = {row[0] for row in jobs}
            self.assertFalse(seeds & seen)
            self.assertEqual(len(jobs), 2 * len(seeds))
            seen.update(seeds)
            for a, b in zip(jobs[::2], jobs[1::2]):
                self.assertEqual((a[:2], a[3]), (b[:2], b[3]))
                self.assertEqual(a[2], "pick")
                self.assertIn(b[2], TRAIN_TOOLS)
        observation, _ = capture(721, "pick", "clear", 0, False)
        with self.assertRaises(ValueError):
            extract((observation, observation))

    def test_view_order_does_not_change_score(self):
        values = np.array([[1, 4, 1], [13, 20, 0], [0.02, 21, 10]])
        np.testing.assert_allclose(score(values), score(values[:, [0, 2, 1]]))
        self.assertLess(score(np.array([20, 17, -24])), 0)


if __name__ == "__main__":
    unittest.main()
