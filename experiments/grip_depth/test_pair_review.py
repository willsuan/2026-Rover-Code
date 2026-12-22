"""Do not treat duplicated, stale or uncalibrated capture data as new evidence."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .pair_review import fixture, prepare, read_arrays
from .scene import Rig


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls.record = fixture(root, 28070, "clear", "pick", False)
            cls.rgb, cls.depth = read_arrays(root / "frames.npz", cls.record["sha256"])

    def test_record_is_unlabeled(self):
        pair = prepare(self.record, self.rgb, self.depth)
        self.assertEqual(len(pair), 2)
        self.assertFalse({"answer", "label", "grip", "center"} & set(self.record))
        self.assertTrue(all(o.candidate.pixel for o in pair))

    def test_clock_calibration_and_epoch(self):
        for key, value in (
            ("seq", 33),
            ("image_ms", 31),
            ("epoch", 3),
            ("sensor_id", "unknown"),
            ("calibration_id", "changed"),
            ("settled", False),
        ):
            rec = deepcopy(self.record)
            rec["frames"][0][2][key] = value
            with self.assertRaises(ValueError):
                prepare(rec, self.rgb, self.depth)
        rec = deepcopy(self.record)
        rec["now_ms"] += 20
        for row in rec["frames"][1]:
            for key in ("image_ms", "depth_ms"):
                row[key] += 12
        with self.assertRaisesRegex(ValueError, "cross-view timing"):
            prepare(rec, self.rgb, self.depth)

    def test_duplicate_payload_and_camera(self):
        rec = deepcopy(self.record)
        for k in ("rotation", "translation_m"):
            rec["cameras"][0][k] = rec["cameras"][1][k]
        with self.assertRaisesRegex(ValueError, "separation"):
            prepare(rec, self.rgb, self.depth)
        rgb, depth = self.rgb.copy(), self.depth.copy()
        for array in (rgb, depth):
            array[1, 2] = array[0, 0]
        with self.assertRaisesRegex(ValueError, "repeated frame"):
            prepare(self.record, rgb, depth)

    def test_optical_offsets(self):
        r = Rig(np.diag([1.0, -1.0, -1.0]), 0.67, (0.024, -0.018))
        origin = np.array([0.03, 0.015, 0.032])
        q = r.rotation @ origin + r.translation
        np.testing.assert_allclose(r.table_point(q), origin, atol=1e-12)

    def test_corrupt_frames(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "frames.npz"
            f.write_bytes(b"not a capture")
            with self.assertRaisesRegex(ValueError, "capture digest"):
                read_arrays(f, self.record["sha256"])


if __name__ == "__main__":
    unittest.main()
