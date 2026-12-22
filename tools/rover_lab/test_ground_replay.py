"""Bind the surveyed mount, mask, recording and separate labels."""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from post_dataset import digest

if find_spec("stereo_quality") and find_spec("rover_replay"):
    from make_ground_fixture import build
    from ground_replay import inspect


@unittest.skipUnless(
    find_spec("stereo_quality") and find_spec("rover_replay"),
    "optional stereo geometry",
)
class TestGroundRecord(unittest.TestCase):
    def test_inspect_and_tamper(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "capture"
            receipt = build(folder)
            source = folder / "depth"
            survey = folder / "survey"
            expected = json.loads((folder / "inspection.json").read_text())
            self.assertEqual(json.loads(json.dumps(receipt)), expected)
            self.assertEqual(receipt["origin"], "synthetic")
            self.assertGreater(receipt["records"][0]["forward_m"], 1.4)
            for i in range(4, 11):
                self.assertLess(receipt["records"][i]["forward_m"], 1.4)
            (folder / "truth.json").write_text("no labels")
            self.assertEqual(receipt, inspect(source, survey))
            manifest = source / "run.json"
            data = json.loads(manifest.read_text())
            data["observations"][2]["use_ns"] = 10
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "survey_binding"):
                inspect(source, survey)
            meta = json.loads((survey / "mount.json").read_text())
            meta["source_sha256"] = digest(manifest.read_bytes())
            (survey / "mount.json").write_text(json.dumps(meta))
            scan = inspect(source, survey)
            self.assertTrue(
                all(d.get("reason") == "ground_reset" for d in scan["records"][2:])
            )
            mask = survey / "occluded.npy"
            payload = mask.read_bytes()
            mask.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "mount_mask"):
                inspect(source, survey)
            mask.write_bytes(payload)
            (source / data["observations"][0]["file"]).write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "changed_depth"):
                inspect(source, survey)
