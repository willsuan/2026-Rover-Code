"""Run locally with python3 -B -m unittest -v test_quality."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import study
else:
    import study


class QualityStudy(unittest.TestCase):
    def test_independent_splits_and_balanced_clean_challenges(self):
        self.assertTrue(set(study.FAMILIES[0]).isdisjoint(study.FAMILIES[1]))
        self.assertEqual(len({s[0] for s in study.SPLITS.values()}), len(study.SPLITS))
        for seed, _, shifted in study.SPLITS.values():
            rows, hard = study.dataset(seed, 12, shifted)
            self.assertEqual(rows.shape, (12, 4, 8))
            self.assertTrue(np.isfinite(rows).all())
            self.assertTrue((rows >= 0).all())
            for i in range(2):
                self.assertEqual(hard[i::2].sum(), 3)
            np.testing.assert_array_equal(rows, study.dataset(seed, 12, shifted)[0])

    def test_injection_changes_each_copy_and_preserves_the_clean_parent(self):
        rng = np.random.default_rng(198)
        for shifted in (False, True):
            for family in study.FAMILIES[shifted]:
                for hard in (False, True):
                    y = study.signal(rng, family, hard)
                    y.setflags(write=False)
                    clean, clipped, gap, stuck = study.variants(rng, y, shifted)
                    np.testing.assert_array_equal(clean, y)
                    self.assertLess(np.ptp(clipped), np.ptp(y))
                    self.assertTrue(np.isin(clipped, y).all())
                    for trace in (gap, stuck):
                        changed = np.flatnonzero(trace != y)
                        self.assertTrue(changed.size > 0)
                        start, end = changed[0], changed[-1] + 1
                        value = 0 if trace is gap else y[start - 1]
                        self.assertTrue((trace[start:end] == value).all())
                        self.assertLessEqual(end - start, 12 if shifted else 24)

    def test_signed_values_and_plateau_lengths(self):
        y = np.array([3.0, 3.0, 0.0, 0.0, 0.0, -1.0])
        values = study.features(y)
        np.testing.assert_allclose(values[:3], [1.0, 0.5, 1.0])
        np.testing.assert_allclose(values, study.features(-3 * y))
        self.assertTrue(np.isfinite(study.features(np.zeros(12))).all())

    def test_strict_threshold_including_ties(self):
        for scores in [np.ones(256), np.arange(256), np.arange(256) // 9]:
            high = scores > study.threshold(scores)
            self.assertLessEqual(high.sum(), 12)
        self.assertEqual(study.threshold(np.arange(256)), 243)

    def test_paired_metrics_and_identical_methods(self):
        flags = np.array([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=bool)
        result = study.summarize(flags, np.array([True, False]))
        self.assertEqual(result["recall"]["flagged"], 5)
        self.assertEqual(result["new_alert_fraction"]["flagged"], 2)
        self.assertEqual(result["hard_clean_false_alarms"]["flagged"], 1)
        self.assertEqual(result["ordinary_clean_false_alarms"]["flagged"], 0)
        for metric in study.compare(dict(rules=flags, logistic=flags)).values():
            self.assertEqual(metric["ci95"], [0.0, 0.0])

    def test_summary_reproduces_and_test_data_cannot_change_cutoffs(self):
        expected = json.loads(
            Path(study.__file__).with_name("summary.json").read_text(encoding="utf-8")
        )
        actual = json.loads(json.dumps(study.run(), allow_nan=False))
        self.assertEqual(actual, expected)
        splits = {"matched": (913, 8, False), "shifted": (914, 8, True)}
        with patch.dict(study.SPLITS, splits):
            changed = study.run()
        self.assertEqual(changed["thresholds"], actual["thresholds"])
        for split in splits:
            self.assertEqual(changed[split]["rules"]["recall"]["total"], 24)


if __name__ == "__main__":
    unittest.main()
