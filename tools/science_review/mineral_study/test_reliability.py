"""Independent checks for the exploratory visible-band reliability comparison."""

from dataclasses import replace
import json
import math
import os
import unittest

import numpy as np

if __package__:
    from . import reliability as r
else:
    import reliability as r

ARCHIVE = os.environ.get("USGS_SPLIB07A")
REPORT = r.ROOT / "reliability_metrics.json"


class Rules(unittest.TestCase):
    def test_inclusive_support_and_equal_training_coverage(self):
        guesses = [("A", "A", v) for v in (0.2, 0.3, 0.5)] + [("B", "B", v) for v in (0.1, 0.4)]
        rule = r.screen(guesses)
        self.assertEqual(rule.labels, {"A"})
        self.assertEqual((rule.base, rule.strict, rule.matched), (0.4, 0.2, 0.2))
        self.assertFalse(rule.accepts("screened", dict(label="B", score=0.1)))
        self.assertTrue(rule.accepts("screened", dict(label="A", score=rule.base)))
        self.assertFalse(rule.accepts("screened", dict(label="A", score=0.5)))

    def test_group_by_predicted_label_and_reject_when_empty(self):
        values = [("A", "A", 0)] * 3 + [("B", "A", 0.4)]
        rule = r.screen(values)
        self.assertFalse(rule.labels)
        self.assertFalse(rule.accepts("matched", dict(label="A", score=0)))
        with self.assertRaises(ValueError):
            r.screen([])
        with self.assertRaises(ValueError):
            r.screen([("A", "A", float("nan"))])

    def test_equal_risks_count_ties(self):
        rule = r.screen([("A", "A", 0.5)] * 3 + [("B", "B", 0.5)])
        self.assertTrue(rule.accepts("matched", dict(label="B", score=0.5)))
        self.assertFalse(rule.accepts("screened", dict(label="B", score=0.5)))

    def test_established_results_and_class_totals(self):
        saved = json.loads(REPORT.read_bytes())
        parent = json.loads((r.ROOT / "metrics.json").read_bytes())["windows"]["visible"]["totals"]
        for name in ("transfer", "retrospective"):
            totals = saved[name]["totals"]
            classes = list(saved[name]["known_by_label"].values())
            self.assertEqual(sum(x["test"] for x in classes), totals["known"]["groups"])
            for m in r.METHODS:
                for field in ("accepted", "correct"):
                    self.assertEqual(
                        sum(x[m][field] for x in classes),
                        totals["known"][m]["screened"][field],
                    )
                for group, block in totals.items():
                    if name == "retrospective":
                        self.assertEqual(block[m]["base"]["accepted"], parent[group][m]["accepted"])
                    for rule in r.RULES:
                        row = block[m][rule]
                        self.assertEqual(row["accepted"] + row["rejected"], block["groups"])
                        if group == "known":
                            self.assertEqual(row["wrong"] + row["correct"], row["accepted"])
                        self.assertLessEqual(row["accepted"], block[m]["base"]["accepted"])
        check = saved["transfer"]
        self.assertEqual(
            check["test"],
            sum(check["skipped"].values()) + sum(row["groups"] for row in check["totals"].values()),
        )


@unittest.skipUnless(ARCHIVE, "Set USGS_SPLIB07A to check the transfer experiment")
class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = r.s.load(ARCHIVE)
        cls.model, cls.test, cls.unique = r.transfer_model(cls.records)
        cls.outside = r.outside_records(ARCHIVE, cls.records)

    def test_measured_receipt(self):
        self.assertEqual(r.s.encode(r.run(ARCHIVE), pretty=True), REPORT.read_bytes())

    def test_disjoint_groups_coverage_and_unseen_labels(self):
        training = {v.group for v in self.model.records}
        self.assertEqual(len(training), 53)
        self.assertTrue(all(x.sensor == "BECK" for x in self.model.records))
        self.assertTrue(all(x.sensor == "ASD" for x in self.test + self.outside))
        self.assertTrue(training.isdisjoint(x.group for x in self.test + self.outside))
        self.assertEqual(len(self.unique), 4)
        self.assertTrue({x.group for x in self.outside}.isdisjoint(x.group for x in self.records))
        self.assertTrue({x.label for x in self.outside}.isdisjoint(r.s.KNOWN + r.s.OUTSIDE))
        usable = [x for x in self.outside if r.s.resample(x.x, x.y, "visible") is not None]
        self.assertEqual((len(usable), len({x.label for x in usable})), (45, 44))

    def test_query_measurements_and_labels_cannot_influence_model_or_threshold(self):
        distorted = [
            replace(x, y=np.full_like(x.y, np.nan), label=r.s.KNOWN[0])
            if x.sensor == "ASD" and x.label in r.s.KNOWN
            else x
            for x in self.records
        ]
        other, _, _ = r.transfer_model(distorted)
        np.testing.assert_array_equal(self.model.weights, other.weights)
        self.assertEqual(r.calibrate(other), r.calibrate(self.model))

    def test_screen_against_direct_shape_distances(self):
        model = self.model
        gate = r.calibrate(model)["shape"]
        values = []
        for i, x in enumerate(model.train[1]):
            d = np.linalg.norm(x - model.train[1], axis=1)
            d[i] = np.inf
            label = model.labels[np.argmin(d)]
            other = d[model.labels != label].min()
            values.append((label, d.min() ** 2 / other, model.labels[i] == label))
        labels = set()
        for index, label in enumerate(r.s.KNOWN):
            matched = [hit for k, _, hit in values if k == index]
            if (1 + sum(matched)) / (2 + len(matched)) >= 0.8:
                labels.add(label)
        self.assertEqual(labels, gate.labels)
        ordered = sorted(v for _, v, _ in values)
        cutoff = ordered[math.ceil(0.8 * len(ordered)) - 1]
        count = sum(r.s.KNOWN[k] in labels and v <= cutoff for k, v, _ in values)
        self.assertAlmostEqual(cutoff, gate.base, places=10)
        self.assertAlmostEqual(ordered[count - 1], gate.matched, places=10)


if __name__ == "__main__":
    unittest.main()
