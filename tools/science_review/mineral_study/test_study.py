"""Offline checks for the mineral-only reference experiment."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from math import ceil
import os
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from . import study as s
else:
    import study as s

ROOT = Path(__file__).parent
ARCHIVE = os.environ.get("USGS_SPLIB07A")


def fixtures():
    """Synthetic numerical fixtures for the tests only."""
    x = s.grid("visible")
    records = []
    for i, label in enumerate(s.KNOWN):
        for fold in s.FOLDS:
            key = f"{label}-{fold}"
            y = 0.5 + 0.1 * np.sin(0.03 * x + 0.6 * i) + 0.01 * fold
            records.append(s.Record(key, key, label, key, "BECK", fold, x, y))
    a, b = records[:2]
    records.append(replace(a, sensor="ASD", id="secondary"))
    records.append(replace(b, label=s.OUTSIDE[0], id="unknown", group="other"))
    return records


class Tests(unittest.TestCase):
    def test_specimen_groups_and_folds(self):
        self.assertEqual(s.specimen("GDS69.a"), s.specimen("GDS69.g"))
        self.assertEqual(s.specimen("HS22.3B"), s.specimen("HS22.1B"))
        self.assertEqual(s.specimen("MPCMA2-B"), s.specimen("MPCMA2-C"))
        self.assertEqual(s.specimen("GDS113a"), s.specimen("GDS113"))
        self.assertNotEqual(s.specimen("GDS70.a"), s.specimen("GDS71.a"))
        groups = {(r.sensor, r.group): (r.label, r.id) for r in fixtures()}
        assignment = s.assign(groups)
        self.assertEqual(assignment, s.assign(dict(reversed(list(groups.items())))))
        for label in s.KNOWN:
            self.assertEqual(
                {assignment[r.group] for r in fixtures() if r.label == label},
                set(s.FOLDS),
            )

    def test_coverage_guards(self):
        x = s.grid("visible")
        y = np.full_like(x, 0.5, dtype=float)
        y[1:6] = -1.23e34
        np.testing.assert_allclose(s.resample(x, y, "visible"), 0.5)
        y[6] = -1.23e34
        self.assertIsNone(s.resample(x, y, "visible"))
        self.assertIsNone(s.resample(x[1:], np.ones(len(x) - 1), "visible"))
        self.assertIsNone(s.resample(x, np.zeros_like(x), "visible"))
        self.assertIsNone(s.resample(x, np.ones_like(x), "near"))
        with self.assertRaises(ValueError):
            s.resample(x[::-1], y, "visible")
        with self.assertRaises(ValueError):
            s.resample(x, np.full_like(y, np.nan), "visible")

    def test_features_gain_and_gap(self):
        x = s.grid("broad")
        values = np.where(x <= 780, 0.25, 0.75)
        raw, shape = s.features(np.stack([values, values * 3]), "broad")
        np.testing.assert_allclose(raw[0], raw[1], atol=1e-12)
        np.testing.assert_allclose(shape[0], shape[1], atol=1e-12)
        # A step across an unused wavelength interval cannot appear as curvature.
        np.testing.assert_allclose(shape[:, 2 * len(x) :], 0, atol=1e-12)
        for v in [-0.1, 0, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                s.features(np.full((1, len(x)), v), "broad")

    def test_balanced_ridge_against_direct_primal_solution(self):
        n = len(s.KNOWN)
        labels = np.array(list(range(n)) * 2 + [0, 0, 3, 7])
        x = np.random.default_rng(27).normal(size=(len(labels), 6))
        weights = (len(labels) / n) / np.bincount(labels)[labels]
        gram = sum(w * np.outer(row, row) for w, row in zip(weights, x))
        targets = np.eye(n)[labels] - 1 / n
        rhs = np.dot(x.T, weights[:, None] * targets)
        expected = np.linalg.solve(gram + np.eye(6) * 0.1, rhs)
        np.testing.assert_allclose(s.fit_ridge(x, labels), expected, atol=1e-11)

    def test_test_label_and_instrument_data_cannot_change_fit(self):
        records = fixtures()
        fit = s.fit_fold(records, 1, "visible")
        self.assertEqual(len(fit.records), 4 * len(s.KNOWN))
        selected = {r.id for r in fit.records}
        for r in fit.records:
            self.assertEqual(r.sensor, "BECK")
            self.assertIn(r.label, s.KNOWN)
            self.assertNotEqual(r.fold, 1)
        mutated = [
            r if r.id in selected else replace(r, y=np.full_like(r.y, np.nan)) for r in records
        ]
        repeated = s.fit_fold(mutated, 1, "visible")
        np.testing.assert_array_equal(fit.weights, repeated.weights)
        self.assertEqual(fit.thresholds, repeated.thresholds)
        extra = s.fit_fold(records, 1, "visible", exclude=[fit.records[0].group])
        self.assertNotIn(fit.records[0].group, {r.group for r in extra.records})
        with self.assertRaises(ValueError):
            s.fit_fold([*records, fit.records[0]], 1, "visible")

    def test_angle_risk_against_explicit_leave_one_out(self):
        model = s.fit_fold(fixtures(), 3, "visible")
        risks = []
        for i, x in enumerate(model.train[0]):
            d = np.linalg.norm(model.train[0] - x, axis=1)
            d[i] = np.inf
            k = int(np.argmin(d))
            rival = d[model.labels != model.labels[k]].min()
            risks.append(float(d[k] ** 2 / rival))
        expected = sorted(risks)[ceil(0.8 * len(risks)) - 1]
        self.assertAlmostEqual(expected, model.thresholds["angle"], places=10)

    def test_aggregate_arithmetic_without_archive(self):
        report = json.loads((ROOT / "metrics.json").read_bytes())
        self.assertEqual(report["archive_sha256"], s.ARCHIVE_SHA256)
        self.assertEqual(report["known"], list(s.KNOWN))
        self.assertEqual(report["outside"], list(s.OUTSIDE))
        for key, w in report["windows"].items():
            self.assertEqual(w["bands"], len(s.grid(key)))
            self.assertEqual([v["fold"] for v in w["folds"]], list(s.FOLDS))
            for m in s.METHODS:
                known = w["totals"]["known"][m]
                self.assertEqual(known["usable"] + w["unavailable"]["known"], 69)
                by_class = [w["classes"][k][m] for k in s.KNOWN]
                by_fold = [v["known"][m] for v in w["folds"]]
                for series in [by_class, by_fold]:
                    for field in (
                        "accepted",
                        "accepted_correct",
                        "accepted_wrong",
                        "correct",
                        "usable",
                        "rejected",
                    ):
                        self.assertEqual(sum(r[field] for r in series), known[field])
                macro = np.mean([row["correct"] / row["usable"] for row in by_class])
                self.assertAlmostEqual(macro, known["balanced_accuracy"], delta=5.1e-7)
                outside = w["totals"]["unknown"][m]
                self.assertEqual(outside["usable"], 41)
                self.assertEqual(
                    sum(w["classes"][k][m]["accepted"] for k in s.OUTSIDE),
                    outside["accepted"],
                )
                for cat in w["totals"].values():
                    d = cat[m]
                    self.assertEqual(d["accepted"] + d["rejected"], d["usable"])
                    if "correct" in d:
                        self.assertEqual(d["accepted_correct"] + d["accepted_wrong"], d["accepted"])
                        self.assertLessEqual(d["accepted_correct"], d["correct"])
                        self.assertLessEqual(d["correct"], d["usable"])
                if m != "ridge":
                    paired = w["paired_known"][m]
                    self.assertEqual(sum(paired.values()), known["usable"])
                    self.assertEqual(
                        paired["ridge_only"] - paired["baseline_only"],
                        w["totals"]["known"]["ridge"]["correct"] - known["correct"],
                    )

    def test_incorrect_archive_rejected_before_parsing(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            s.load(ROOT / "metrics.json")


@unittest.skipUnless(ARCHIVE, "Set USGS_SPLIB07A for independent checks on the original archive")
class MeasuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = s.load(ARCHIVE)
        cls.report, cls.examples = s.run(ARCHIVE)

    def test_repeated_archive_matches_saved_metrics(self):
        self.assertEqual(s.encode(self.report, pretty=True), (ROOT / "metrics.json").read_bytes())

    def test_no_repeated_group_or_exact_curve_across_train_and_test(self):
        for window in s.SEGMENTS:
            for fold in s.FOLDS:
                model = s.fit_fold(self.records, fold, window)
                groups = {r.group for r in model.records}
                train = {s.resample(r.x, r.y, window).tobytes() for r in model.records}
                self.assertEqual(len(train), len(groups))
                for r in self.records:
                    if r.fold == fold:
                        self.assertNotIn(r.group, groups)
                        x = s.resample(r.x, r.y, window)
                        if x is not None:
                            self.assertNotIn(x.tobytes(), train)

    def test_every_ui_neighbor_from_independent_cosine_ranking(self):
        data = self.examples
        traces = data["traces"]
        cases = data["cases"]
        self.assertEqual(data["counts"], dict(Counter(r["category"] for r in cases)))
        self.assertEqual(len({r["id"] for r in cases}), len(cases))
        full = {r.id: s.resample(r.x, r.y, "visible") for r in self.records if r.sensor == "BECK"}
        for key, x in full.items():
            np.testing.assert_allclose(traces[key]["values"], x, rtol=0, atol=5.1e-7)
        known = [r for r in self.records if r.sensor == "BECK" and r.label in s.KNOWN]
        expected_pairs = {
            frozenset((a.id, b.id))
            for a, b in combinations(known, 2)
            if a.fold == b.fold and a.label != b.label
        }
        self.assertEqual(
            {frozenset(r["ids"]) for r in cases if r["category"] == "mixture"},
            expected_pairs,
        )
        for case in cases:
            fold = case["fold"]
            ids = case["ids"]
            self.assertTrue(all(traces[k]["fold"] == fold for k in ids))
            self.assertEqual(case["actual"], " + ".join(traces[k]["label"] for k in ids))
            query = np.mean([full[k] for k in ids], axis=0)
            candidates = [r.id for r in known if r.fold != fold]
            x = np.stack([full[k] for k in candidates])
            sim = np.dot(x, query) / (np.linalg.norm(x, axis=1) * np.linalg.norm(query))
            top = np.argsort(-sim)[:2]
            self.assertEqual([v["id"] for v in case["neighbors"]], [candidates[i] for i in top])
            np.testing.assert_allclose(
                [v["angleDeg"] for v in case["neighbors"]],
                np.rad2deg(np.arccos(sim[top])),
                atol=5.1e-7,
                rtol=0,
            )
            self.assertEqual(traces[candidates[top[0]]]["label"], case["angle"]["label"])
            for m in s.METHODS:
                self.assertEqual(case[m]["accepted"], case[m]["score"] <= case[m]["threshold"])


if __name__ == "__main__":
    unittest.main()
