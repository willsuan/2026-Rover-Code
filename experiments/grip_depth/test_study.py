"""Fast synthetic invariants. No training or precomputed outputs required."""

import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch

from .center import recenter
from .dataset import DTYPE, pair, schedule
from .model import Verifier, normalize, save, restore
from .proposal import propose, plane
from .scene import make, View, N, F, KNOWN, UNSEEN
from .score import choose, metrics


class Study(unittest.TestCase):
    def test_split_isolation(self):
        sets = {
            name: {i for i, _, _ in schedule(name)} for name in ("fit", "tune", "test")
        }
        self.assertFalse(
            sets["fit"] & sets["tune"] or sets["test"] & (sets["tune"] | sets["fit"])
        )
        self.assertTrue(set(UNSEEN).isdisjoint({k for _, _, k in schedule("tune")}))
        self.assertEqual(len(sets["test"]), 2700)

    def test_render_and_no_label_leakage(self):
        for k, label in enumerate(KNOWN + UNSEEN):
            view, truth = make(65 + k, label, "gravel")
            self.assertFalse(truth.hit((80, 80)))
            self.assertEqual(set(vars(view)), {"rgb", "depth", "focal"})
            self.assertTrue(np.isfinite(view.depth).any())
            a, b = pair((24 + k, "clear", label))
            self.assertFalse(b[1][-2])
            self.assertEqual(a[0].shape, (4, 96, 80))
            self.assertEqual(a[1][0], b[1][0])
        v, t = make(0, "pick", "clear")
        self.assertTrue(t.hit(propose(v).pixel))

    def test_cross_section(self):
        for k in range(5):
            v, t = make(k, "pick", "clear")
            result = recenter(v, propose(v))
            self.assertTrue(t.hit(result.pixel))
            self.assertGreaterEqual(result.support, 3)
        no_depth = View(v.rgb, np.full_like(v.depth, np.nan))
        self.assertIsNone(recenter(no_depth, propose(v)).pixel)

    def test_degenerate_plane(self):
        z = np.full((N, N), np.nan, np.float32)
        view = View(np.zeros((N, N, 3), np.uint8), z)
        self.assertIsNone(propose(view).pixel)
        z.fill(0.82)
        self.assertIsNone(propose(view).pixel)
        n, d, _, _ = plane(z, F)
        self.assertAlmostEqual(d, 0.82, places=4)
        self.assertAlmostEqual(n[2], 1.0, places=5)

    def test_ties_and_abstentions(self):
        rows = np.zeros(6, dtype=DTYPE)
        rows["label"][::2] = "pick"
        rows["label"][1::2] = "rod"
        rows["hit"][[0, 2]] = True
        s = np.array([0.85, 0.75, 0.75, 0.02, 0.6, 0.55])
        cut = choose(rows, s, 0)
        report = metrics(rows, s >= cut)
        self.assertEqual(report["hits"], 1)
        self.assertEqual(report["wrong_tool"], 0)
        self.assertEqual(report["paired_success"], 1)
        self.assertEqual(metrics(rows, s >= choose(rows, s, 1))["hits"], 2)
        with self.assertRaises(ValueError):
            choose(rows, s * np.nan, 0)

    def test_restore_numerical(self):
        torch.set_num_threads(1)
        net = Verifier().eval()
        x = normalize(np.full((1, 4, 96, 80), 123, np.uint8))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            save(path, net)
            new = restore(path)
            self.assertTrue(torch.allclose(net(x), new(x), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
