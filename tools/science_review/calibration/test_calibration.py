"""Synthetic contract fixtures only. No field measurements or reference results."""

import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from . import evaluate as study
else:
    import evaluate as study


HERE = Path(__file__).resolve().parent
FIXTURES = r"""
globalThis.crypto ??= require("node:crypto").webcrypto;
const P = require("../project.js");
const mode = process.argv[1];
async function make() {
  const files = [];
  for (let j = 0; j < 4; j++) {
    const changed = j === 3;
    // Positive tests exercise the user-origin contract with invented numbers.
    const p = P.newProject("run" + j, changed && mode === "simulated");
    for (let i = 0; i < 3; i++) {
      const s = P.sample({id: "sample" + i, site: "site" + j});
      if (changed && i === 1 && mode === "sample_case") s.id = "SAMPLE0";
      const n = changed && mode.startsWith("duplicate") ? i : j * 3 + i;
      const info = P.metadata({
        id: "a", instrument: changed && mode === "instrument" ? "other" : "synthetic",
        settings: changed && mode === "settings" ? "other" : "synthetic",
        capturedAt: "2026-01-01T00:" + String(10+j*3+i) + ":00Z",
        dark: changed && mode === "dark" ? "" : "d", reference: "r"
      });
      if (changed && mode === "same_ref") info.reference = " D ";
      if (changed && mode === "placeholder") info.settings = "TBD";
      if (mode.startsWith("pos_") && !(changed && mode === "pos_missing")) {
        info.positionSource = mode === "pos_commanded" || (changed && mode === "pos_source")
          ? "commanded" : "measured";
        info.positionMm = changed && mode === "pos_value" ? 1.5 : 1;
      }
      const header = changed && mode === "intensity" ? "intensity_counts" : "absorbance_od";
      const nm = changed && mode === "grid" ? 281 : 280;
      const pad = changed && mode === "duplicate_numeric" ? ".00" : "";
      const middle = changed && mode === "interior" ? 254.01 : 254;
      const text = "wavelength_nm,"+header+"\n240,-0.02\n"+middle+","+n+pad+"\n"+nm+","+(n%5)+"\n";
      s.scans.push(await P.reading("trace.csv", text, info));
      if (i === 0 && mode === "repeat") {
        s.scans.push(await P.reading("other.csv",text.replace("-0.02","-0.01"),{...info,id:"b"}));
      }
      if (changed && i === 0 && mode.startsWith("extra_")) {
        const other = mode === "extra_self" ? "9.00" : "0.00";
        const x = mode === "extra_grid" ? 255 : 254;
        const copy = "wavelength_nm,absorbance_od\n240,-0.02\n"+x+","+other+"\n280,"+
          (mode === "extra_self" ? 4 : 0)+"\n";
        const id = mode === "extra_case" ? "A" : "b";
        s.scans.push(await P.reading("repeat.csv",copy,{...info,id}));
      }
      p.samples.push(s);
    }
    files.push(await P.serialize(p));
  }
  process.stdout.write(JSON.stringify(files));
}
make().catch(e=>{console.error(e.message); process.exitCode=1;});
"""


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=study.HEADER)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = [self.root / f"synthetic-{i}.json" for i in range(4)]
        self.make()

    def make(self, mode="default"):
        result = subprocess.run(
            ["node", "-e", FIXTURES, mode], cwd=HERE, check=True, capture_output=True
        )
        self.rows = []
        for j, (path, raw) in enumerate(zip(self.paths, json.loads(result.stdout))):
            path.write_text(raw, encoding="utf-8")
            for i, sample in enumerate(json.loads(raw)["project"]["samples"]):
                n = j * 3 + i
                self.rows.append(
                    dict(
                        run=f"run{j}",
                        site=f"site{j}",
                        sample_id=sample["id"],
                        scan_id="a",
                        trace_sha256=sample["scans"][0]["sha256"],
                        specimen_id=f"physical{n}",
                        session_id=f"session{j}",
                        lab_result_id=f"ref{n}",
                        matrix="water",
                        reference_type="independent_lab",
                        doc_mg_l=str(10 + 2 * n),
                    )
                )

    def evaluate(self):
        return study.evaluate(self.paths, csv_bytes(self.rows), 254.0)

    def test_complete_cli_and_template_never_create_answers(self):
        def cli(*args):
            return subprocess.run(
                [sys.executable, "-B", HERE / "evaluate.py", *args], text=True, capture_output=True
            )

        template = self.root / "labels.csv"
        result = cli("template", *self.paths, "--out", template)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            template.read_text(encoding="utf-8").splitlines()[0],
            (HERE / "labels-header.csv").read_text(encoding="utf-8").strip(),
        )
        rows = list(csv.DictReader(io.StringIO(template.read_text(encoding="utf-8"))))
        self.assertEqual(len(rows), 12)
        for row, expected in zip(rows, self.rows):
            for k in study.HEADER:
                self.assertEqual(row[k], expected[k] if k in study.KEY else "")
        labels = self.root / "mock.csv"
        labels.write_bytes(csv_bytes(self.rows))
        out = self.root / "scores.json"
        command = ("evaluate", labels, *self.paths, "--band-nm", "254", "--out", out)
        result = cli(*command)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(out.read_bytes())
        self.assertEqual(report["specimens"], 12)
        self.assertEqual(report["independent_blocks"], 4)
        expected_grid = hashlib.sha256(struct.pack("<3d", 240, 254, 280)).hexdigest()
        self.assertEqual(report["grid_sha256"], expected_grid)
        self.assertLess(report["pooled"]["single_band"]["mae"], 1e-12)
        self.assertEqual(report["format"], "water-doc-evaluation-2")
        self.assertEqual(report["pls_max_components"], 2)
        self.assertLess(report["pooled"]["pls2"]["mae"], 1e-12)
        self.assertEqual(report["pooled"]["pls2"]["negative_estimates"], 0)
        self.assertGreater(report["pooled"]["mean"]["mae"], 1.0)
        self.assertEqual(sum(f["test"] for f in report["groups"]), 12)
        self.assertNotIn("physical0", out.read_text(encoding="utf-8"))
        self.assertNotEqual(cli(*command).returncode, 0)
        self.assertEqual(json.loads(out.read_bytes()), report)

    def test_reject_ineligible_packets(self):
        for mode, problem in [
            ("simulated", "Simulation"),
            ("intensity", "OD"),
            ("grid", "grid"),
            ("interior", "grid mismatch"),
            ("dark", "context"),
            ("same_ref", "dark and reference"),
            ("placeholder", "settings"),
            ("sample_case", "ambiguous sample"),
            ("extra_case", "ambiguous reading"),
            ("instrument", "instrument"),
            ("settings", "settings"),
            ("duplicate_numeric", "numerical"),
            ("duplicate_exact", "Reused trace_sha256"),
        ]:
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, problem):
                self.make(mode)
                self.evaluate()

    def test_position_source_and_value_are_both_required_for_comparison(self):
        self.assertEqual(self.evaluate()["optical_position"]["source"], "unknown")
        self.assertIn("warning", self.evaluate()["optical_position"])
        for mode, value in [
            ("pos_missing", "unknown"),
            ("pos_value", "measured 1.5 mm"),
            ("pos_source", "commanded 1 mm"),
        ]:
            self.make(mode)
            self.assertEqual(len(study.packets(self.paths)["scans"]), 12)
            with self.assertRaisesRegex(ValueError, f"run3/sample0/a.*{value}.*run0/sample0/a"):
                self.evaluate()
        self.make("pos_commanded")
        position = self.evaluate()["optical_position"]
        self.assertEqual(position["source"], "commanded")
        self.assertIn("warning", position)
        self.make("pos_measured")
        self.assertEqual(self.evaluate()["optical_position"], {"source": "measured", "mm": 1})

    def test_selected_trace_copied_to_another_specimens_unselected_repeat(self):
        self.make("extra_duplicate")
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "Duplicate numerical trace") as error:
                self.evaluate()
            self.assertIn("run0/sample0/a", str(error.exception))
            self.assertIn("run3/sample0/b", str(error.exception))
            self.paths.reverse()
        for mode in ("extra_grid", "extra_self"):
            self.make(mode)
            self.assertEqual(self.evaluate()["specimens"], 12)

    def test_project_and_scan_checksums_and_duplicate_packet(self):
        with self.assertRaisesRegex(ValueError, "one packet per run"):
            study.packets(self.paths + self.paths[:1])
        for key in ("notes", "scan"):
            raw = json.loads(self.paths[1].read_bytes())
            sample = raw["project"]["samples"][0]
            if key == "notes":
                sample["notes"] = "altered"
            else:
                file = sample["scans"][0]
                file["text"] = file["text"].replace("-0.02", "-0.03")
            self.paths[0].write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.evaluate()

    def test_reference_ids_units_and_values(self):
        for key, value in [
            ("session_id", ""),
            ("specimen_id", "PHYSICAL1"),
            ("lab_result_id", "ref1"),
            ("run", "unknown"),
            ("site", "na"),
            ("matrix", "different"),
            ("reference_type", "simulated"),
            ("doc_mg_l", "NaN"),
            ("doc_mg_l", "1e309"),
            ("doc_mg_l", "1e-400"),
            ("doc_mg_l", "-1"),
            ("doc_mg_l", "0.1 ppm"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                study.labels(csv_bytes([dict(self.rows[0], **{key: value}), *self.rows[1:]]))
        with self.assertRaisesRegex(ValueError, "header"):
            study.labels(csv_bytes(self.rows).replace(b"doc_mg_l", b"doc_g_l"))
        # Independent results may have identical values.
        self.rows[0]["doc_mg_l"] = self.rows[1]["doc_mg_l"]
        self.assertEqual(len(study.labels(csv_bytes(self.rows))), 12)

    def test_exact_join_and_one_selected_scan_per_sample(self):
        self.make("repeat")
        scans = study.packets(self.paths)["scans"]
        self.assertEqual(len(scans), 16)
        self.assertEqual(self.evaluate()["specimens"], 12)
        second = dict(self.rows[0], specimen_id="different", lab_result_id="extra")
        second.update(scans[1])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            study.evaluate(self.paths, csv_bytes(self.rows + [second]), 254.0)
        self.rows[0]["site"] = "wrong"
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.evaluate()
        self.rows.pop(0)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.evaluate()

    def test_unmatched_and_permuted_labels(self):
        expected = self.evaluate()
        self.paths.reverse()
        self.rows.reverse()
        actual = self.evaluate()
        self.assertNotEqual(expected.pop("labels_sha256"), actual.pop("labels_sha256"))
        self.assertEqual(actual, expected)
        extra = dict(
            self.rows[0], specimen_id="different", lab_result_id="extra", trace_sha256="b" * 64
        )
        with self.assertRaisesRegex(ValueError, "unmatched"):
            study.evaluate(self.paths, csv_bytes(self.rows + [extra]), 254.0)

    def test_missing_band(self):
        with self.assertRaisesRegex(ValueError, "wavelength"):
            study.evaluate(self.paths, csv_bytes(self.rows), 255.0)

    def test_254_line_reports_extrapolation_worst_error_and_impossible_estimates(self):
        # Link two entire runs through one shared session. The uneven holdouts
        # distinguish specimen-weighted errors from equal-group averaging.
        self.rows[3]["session_id"] = "SESSION2"
        x = np.arange(12, dtype=float)
        y = np.maximum(0.5, 2 * x - 5)
        for row, label in zip(self.rows, y):
            row["doc_mg_l"] = str(label)
        report = self.evaluate()
        self.assertEqual(report["independent_blocks"], 3)
        self.assertEqual(report["single_band_nm"], 254)
        self.assertEqual(report["single_band_outside_training_range"], 6)
        self.assertEqual(report["references_outside_training_range"], 6)
        residuals, group_mae = [], []
        for group in report["groups"]:
            runs = group["held_out"]["run"]
            held = np.array([row["run"] in runs for row in self.rows])
            low, high = x[~held].min(), x[~held].max()
            self.assertEqual(group["single_band_training_range_od"], [low, high])
            # Independent fit with an intercept on the exact 254 nm channel.
            design = np.column_stack([x, np.ones(len(x))])
            beta = np.linalg.lstsq(design[~held], y[~held], rcond=None)[0]
            pred = design[held] @ beta
            err = pred - y[held]
            residuals.extend(err)
            group_mae.append(np.abs(err).mean())
            actual = group["errors"]["single_band"]
            self.assertEqual(actual["negative_estimates"], (pred < 0).sum())
            self.assertAlmostEqual(actual["worst_absolute_error"], np.abs(err).max())
            self.assertAlmostEqual(actual["bias"], err.mean())
        pooled = report["pooled"]["single_band"]
        self.assertEqual(pooled["negative_estimates"], 3)
        self.assertAlmostEqual(pooled["worst_absolute_error"], 5.5)
        self.assertAlmostEqual(pooled["mae"], np.abs(residuals).mean())
        self.assertAlmostEqual(pooled["equal_group_mae"], np.mean(group_mae))
        self.assertAlmostEqual(pooled["rmse"], np.sqrt(np.mean(np.square(residuals))))

    def test_ridge_matches_primal_fit_and_preserves_training_data(self):
        rng = np.random.default_rng(494)
        train, query, y = rng.normal(size=(14, 8)), rng.normal(size=(5, 8)), rng.random(14)
        for constant in (False, True):
            if constant:
                train[:, -1] = 0.1
            use = np.ptp(train, axis=0) > 0
            center, scale = train[:, use].mean(axis=0), train[:, use].std(axis=0)
            x = (train[:, use] - center) / scale
            z = (query[:, use] - center) / scale
            coef = np.linalg.solve(x.T @ x + use.sum() * np.eye(use.sum()), x.T @ (y - y.mean()))
            before = [a.copy() for a in (train, query, y)]
            output, _ = study.estimate(train, y, query, 2)
            np.testing.assert_allclose(output["ridge"], y.mean() + z @ coef, atol=1e-12)
            for a, b in zip((train, query, y), before):
                np.testing.assert_array_equal(a, b)

    def test_full_spectral_grid_under_strict_numerical_checks(self):
        rng = np.random.default_rng(188)
        x = rng.normal(size=(72, 451))
        y = rng.uniform(0, 5, len(x))
        z = rng.normal(size=(24, 451))
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            outputs, fit = study.estimate(x, y, z, 4)
        self.assertEqual(fit["ridge_channels"], 451)
        self.assertEqual(fit["pls_components"], 2)
        self.assertTrue(all(np.isfinite(v).all() for v in outputs.values()))
        with np.errstate(over="raise", invalid="raise"), self.assertRaises(FloatingPointError):
            study.checked_dot(np.array([1e300]), np.array([1e300]))

    def test_transitive_blocks_and_too_few_groups(self):
        self.rows[0]["session_id"] = "SESSION1"
        self.rows[2]["site"] = "site2"
        with self.assertRaisesRegex(ValueError, "three independent"):
            study.blocks(self.rows)
        self.rows[2]["site"] = "site0"
        self.assertIn(list(range(6)), study.blocks(self.rows))
        with self.assertRaisesRegex(ValueError, "four training"):
            study.blocks(self.rows[::3])
        with self.assertRaisesRegex(ValueError, "variation"):
            study.estimate(np.ones((4, 3)), np.ones(4), np.ones((1, 3)), 1)

    def test_no_held_out_preprocessing_or_reference_leakage(self):
        before = self.evaluate()
        for row in self.rows[:3]:
            row["doc_mg_l"] = str(float(row["doc_mg_l"]) + 100)
        after = self.evaluate()
        for result in (before, after):
            self.assertEqual(len(result["groups"]), 4)
        i = next(i for i, g in enumerate(before["groups"]) if g["held_out"]["site"] == ["site0"])
        for key in ("mean", "single_band", "ridge", "pls2"):
            self.assertAlmostEqual(
                after["groups"][i]["errors"][key]["bias"],
                before["groups"][i]["errors"][key]["bias"] - 100,
            )
        x = np.array([[i, 0.0] for i in range(4)])
        y = x[:, 0]
        pred, fit = study.estimate(x, y, np.array([[2.0, 4.0], [1e6, 1e6]]), 1)
        self.assertEqual(
            fit, {"single_band_constant": True, "ridge_channels": 1, "pls_components": 1}
        )
        np.testing.assert_allclose(pred["pls2"], [2.0, 1e6])
        self.assertAlmostEqual(pred["single_band"][0], 1.5)
        self.assertAlmostEqual(pred["ridge"][0], 1.5 + 0.5 * 4 / 5)

    def test_rank_zero_pls_falls_back_to_training_mean(self):
        x = np.ones((6, 3))
        y = np.arange(6, dtype=float)
        for train in [x, np.outer([1, 2, 3, 3, 2, 1], x[0])]:
            outputs, fit = study.estimate(train, y, np.full((3, 3), 42.0), 0)
            np.testing.assert_equal(outputs["pls2"], np.full(3, y.mean()))
            self.assertEqual(fit["pls_components"], 0)

    def test_two_pls_directions_agree_with_independent_subspace_solve(self):
        rng = np.random.default_rng(312)
        x, y, z = rng.normal(size=(14, 17)), rng.normal(size=14), rng.normal(size=(8, 17))
        a, b = x - x.mean(0), y - y.mean()
        first = a.T @ b
        directions = np.column_stack([first, a.T @ (a @ first)])
        pred, info = study.estimate(x, y, z, 4)
        self.assertEqual(info["pls_components"], 2)
        beta = np.linalg.lstsq(a @ directions, b, rcond=None)[0]
        expected = y.mean() + (z - x.mean(0)) @ directions @ beta
        np.testing.assert_allclose(pred["pls2"], expected, atol=1e-12)
        more, _ = study.estimate(x, y, np.vstack((z, 1000 * z)), 4)
        np.testing.assert_allclose(more["pls2"][: len(z)], expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
