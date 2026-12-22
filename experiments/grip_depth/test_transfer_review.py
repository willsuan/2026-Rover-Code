"""Receipt and replay failures without distributing model weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .transfer_review import replay


class Recording(unittest.TestCase):
    def test_no_partial_or_relabelled_replay(self):
        scenario = dict(seed=493, case="near", style="holes", label="pick")
        with (
            TemporaryDirectory() as folder,
            patch(
                "grip_depth.transfer_review._observe",
                return_value=(dict(outcome="missing_geometry"), None, None),
            ),
        ):
            root = Path(folder) / "capture"
            original = replay(root, None, None, recipe=scenario)
            self.assertEqual(original["score"]["outcome"], "abstained")
            self.assertFalse(original["approval"])
            self.assertFalse((root / "transfer.json").exists())
            for key in (
                "review.json",
                "capture.json",
                "frames.npz",
                "observation.json",
                "recipe.json",
            ):
                blob = (root / key).read_bytes()
                with self.subTest(key=key), self.assertRaises(ValueError):
                    (root / key).write_bytes(blob + b" ")
                    replay(root, None, None)
                (root / key).write_bytes(blob)
            self.assertEqual(replay(root, None, None), original)
            with self.assertRaises(FileExistsError):
                replay(root, None, None, recipe=scenario)
            (root / "transfer.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "unexpected trial artifact"):
                replay(root, None, None)

    def test_false_proposal_counted_even_if_would_be_blocked(self):
        with (
            TemporaryDirectory() as folder,
            patch(
                "grip_depth.transfer_review._observe",
                return_value=(dict(outcome="observed"), True, None),
            ),
        ):
            root = Path(folder) / "case"
            result = replay(
                root,
                None,
                None,
                recipe=dict(seed=369, case="pinch", label="mallet", style="clear"),
            )
            self.assertEqual(result["score"]["outcome"], "wrong_tool")
            self.assertFalse(result["score"]["dynamics_run"])

    def test_reject_non_fixture(self):
        with TemporaryDirectory() as folder:
            for bad in (
                dict(seed=True),
                dict(label="unknown"),
                dict(extra=True),
                dict(case="unknown"),
            ):
                recipe = dict(seed=369, case="pinch", label="mallet", style="clear")
                recipe.update(bad)
                with self.assertRaises(ValueError):
                    replay(Path(folder) / "capture", None, None, recipe=recipe)


if __name__ == "__main__":
    unittest.main()
