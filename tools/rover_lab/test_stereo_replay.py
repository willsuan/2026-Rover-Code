"""Optional two-view integration. Add experiments and perception to PYTHONPATH."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from make_stereo_fixture import generate
from post_replay import replay as check

if find_spec("stereo_quality"):
    from stereo_replay import Timeline, header, replay


@unittest.skipUnless(find_spec("stereo_quality"), "optional stereo experiment")
class TestStereoReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "pairs"
        self.dest = self.root / "depth"
        generate(self.source)
        self.spec = json.loads((self.source / "run.json").read_text())

    def test_observed_and_rejected_with_clock_latch(self):
        result = replay(self.source, self.dest)
        self.assertEqual(result["records"], 10)
        self.assertEqual(result["with_depth"], 5)
        self.assertEqual(
            [r["reason"] for r in result["timings"]],
            [
                None,
                None,
                "skew",
                "stereo_identity",
                "expired",
                None,
                None,
                None,
                "clock_reset",
                "clock_reset",
            ],
        )
        items = check(self.dest)
        self.assertEqual(
            [r["status"] for r in items], ["OBSERVED"] * 2 + ["REFUSED"] * 8
        )
        self.assertAlmostEqual(items[0]["optical_m"][2], 1.68, delta=0.01)
        self.assertEqual(items[5]["reason"], "wrong_marker")
        self.assertEqual(items[6]["reason"], "range_disagreement")
        self.assertEqual(items[7]["reason"], "no_marker")
        with np.load(self.dest / "pair-000009.npz", allow_pickle=False) as q:
            self.assertTrue(np.isnan(q["z_m"]).all())
        copy = replay(self.source, self.root / "again")
        self.assertEqual(copy["run_sha256"], result["run_sha256"])
        with self.assertRaises(ValueError):
            replay(self.source, self.dest)

    def test_header(self):
        header(self.spec)
        for change in [
            dict(epoch=True),
            dict(origin="unknown"),
            dict(fixture={}),
            dict(serial=" "),
            dict(marker_id=51),
            dict(edge_m=float("inf")),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                header(self.spec | change)

    def test_timestamp_boundaries(self):
        row = self.spec["observations"][0]
        for diff, reason in [
            (dict(right_ns=row["left_ns"] - 1_500_000), None),
            (dict(right_ns=row["left_ns"] - 1_500_001), "skew"),
            (dict(left_ns=0), "missing_exposure"),
            (dict(left_ns=row["ready_ns"] + 1), "future"),
            (dict(ready_ns=row["left_ns"] + 199_499_999), None),
            (dict(ready_ns=row["left_ns"] + 199_500_000), "expired"),
        ]:
            with self.subTest(diff=diff):
                self.assertEqual(Timeline(self.spec).check(row | diff), reason)
        with self.assertRaises(ValueError):
            Timeline(self.spec).check(row | dict(left_ns=False))
        t = Timeline(self.spec)
        self.assertIsNone(t.check(row))
        self.assertEqual(t.check(row), "repeat")
        self.assertEqual(t.check(row | dict(left_ns=row["left_ns"] - 1)), "clock_reset")
        self.assertEqual(t.check(self.spec["observations"][1]), "clock_reset")

    def test_records_require_all_raw_frames(self):
        np.savez(self.source / "2.npz", left=np.zeros((480, 640), np.uint8))
        with self.assertRaises(ValueError):
            replay(self.source, self.dest)
        self.assertFalse(self.dest.exists())
