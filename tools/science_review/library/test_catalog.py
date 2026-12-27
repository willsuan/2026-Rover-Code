"""Synthetic checks and optional exhaustive comparison against both original inputs."""

from contextlib import closing
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

if __package__:
    from . import catalog
else:
    import catalog


MINERALS = os.environ.get("ROVER_MINERAL_EXAMPLES")
WORKBOOK = os.environ.get("ROVER_HARVEY_WORKBOOK")
PARSER = Path(__file__).resolve().parents[1] / "traces.js"


class CatalogChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        self.db.executescript(catalog.SCHEMA.read_text(encoding="utf-8"))
        for domain, unit in [("reflectance", "fraction"), ("absorbance", "OD")]:
            self.db.execute(
                "INSERT INTO sources VALUES (?, ?, 'nm', ?, ?, ?, ?, ?, ?, ?, ?)",
                (domain, unit) + ("fixture",) * 8,
            )
            # Identical wavelength grids must never enable cross-domain comparison.
            catalog.add_axis(self.db, domain, [450, 500, 550])
        for key, role, fold in [
            ("m1", "known", 1),
            ("m2", "known", 2),
            ("m3", "known", 2),
            ("out", "outside", 3),
        ]:
            row = (key, "reflectance", key, key, "fixture", role, fold, None)
            catalog.add_trace(self.db, row, [1.0, 2.0, 3.0], 3)
        for key, group, count in [
            ("a1", "x", 1),
            ("a2", "x", 1),
            ("a3", "xy", 2),
            ("hold", "xyz", 3),
        ]:
            role = "development" if count <= 2 else "challenge"
            row = (key, "absorbance", key, group, group, role, None, count)
            catalog.add_trace(self.db, row, [1.0, 2.0, 3.0], 3)
            self.db.execute(
                "INSERT INTO concentrations VALUES (?, 'absorbance', 1, ?, ?, 0)",
                (key, int(count >= 2), int(count >= 3)),
            )

    def test_candidate_groups_and_folds(self):
        self.assertEqual(catalog.candidates(self.db, "m2"), ["m1"])
        self.assertEqual(catalog.candidates(self.db, "out"), ["m1", "m2", "m3"])
        self.assertEqual(catalog.candidates(self.db, "a1"), ["a3"])
        self.assertEqual(catalog.candidates(self.db, "hold"), ["a1", "a2", "a3"])

    def test_rejected_comparisons_include_identical_values_and_axis(self):
        for query, ref in [
            ("m1", "a1"),
            ("hold", "m1"),
            ("m2", "m3"),
            ("m1", "out"),
            ("a2", "hold"),
            ("a1", "a2"),
            ("m1", "m1"),
            ("bad", "a1"),
        ]:
            with self.subTest(query=query, ref=ref), self.assertRaises(ValueError):
                catalog.neighbors(self.db, query, reference=ref)

    def test_readings_cannot_cross_domains(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE readings SET domain='absorbance' WHERE sample_id='m1'")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE samples SET role='development' WHERE id='hold'")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE samples SET fold=NULL WHERE id='out'")

    def test_predictions_ignore_challenge_targets(self):
        before = catalog.neighbors(self.db, "hold")
        self.db.execute("UPDATE concentrations SET cu_mol_l=99 WHERE sample_id='hold'")
        self.db.execute("UPDATE samples SET label='different' WHERE id='hold'")
        self.assertEqual(before, catalog.neighbors(self.db, "hold"))
        self.assertEqual([r["reference_id"] for r in before], ["a1", "a2", "a3"])

    def test_angle_and_axis(self):
        self.assertAlmostEqual(catalog.angle([1, 0], [0, 1]), 90)
        self.assertAlmostEqual(catalog.angle([1, 0], [-1, 0]), 180)
        for bad in [[], [0, 0], [1]]:
            with self.assertRaises(ValueError):
                catalog.angle([1, 0], bad)
        for bad in [[0], [1, 1], [2, 1], [1, math.nan]]:
            with self.assertRaises(ValueError):
                catalog.add_axis(self.db, "absorbance", bad)

    def test_fail_closed_on_changed_input_or_incomplete_export(self):
        bad = self.folder / "bad"
        bad.write_text('{"axis":[1],"traces":{}}', encoding="utf-8")
        with self.assertRaises(ValueError):
            catalog.load_absorbance(self.db, bad)
        with self.assertRaises(ValueError):
            catalog.build(bad, bad, self.folder / "test.db")
        self.assertFalse((self.folder / "test.db").exists())
        for key in ("m1", "a1"):
            with self.assertRaises(ValueError):
                catalog.export(self.db, key, self.folder / "test.csv")
        self.assertFalse((self.folder / "test.csv").exists())


@unittest.skipUnless(MINERALS and WORKBOOK, "Set ROVER_MINERAL_EXAMPLES and ROVER_HARVEY_WORKBOOK")
class SourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.path = cls.folder / "reference.sqlite3"
        catalog.build(Path(MINERALS), Path(WORKBOOK), cls.path)
        cls.db = catalog.connect(cls.path)
        cls.addClassCleanup(cls.db.close)

    def test_all_original_values_and_metadata(self):
        from openpyxl import load_workbook

        j = json.loads(Path(MINERALS).read_bytes())
        records = {r["id"]: dict(r) for r in self.db.execute("SELECT * FROM samples")}
        self.assertEqual(len(records), 190)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM readings").fetchone()[0], 58830)
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM readings WHERE value < 0").fetchone()[0], 683
        )
        for sid, source in j["traces"].items():
            r = records[sid]
            self.assertEqual(
                (r["sample_name"], r["label"], r["group_id"], r["fold"]),
                (source["name"], source["label"], source["group"], source["fold"]),
            )
            self.assertEqual(catalog.vector(self.db, sid), source["values"])
        with closing(load_workbook(WORKBOOK, read_only=True, data_only=True)) as book:
            header, *rows = book["allSpec"].values
        for domain, nm in [("reflectance", j["axis"]), ("absorbance", list(header[7:]))]:
            grid = self.db.execute(
                "SELECT wavelength_nm FROM axis WHERE domain=? ORDER BY channel", (domain,)
            )
            self.assertEqual([p[0] for p in grid], nm)
        for i, row in enumerate(rows, 2):
            sid = f"row-{i:02d}"
            r = catalog.get_record(self.db, sid)
            self.assertEqual((r["sample_name"], r["label"], r["components"]), row[:3])
            self.assertEqual(tuple(r["concentrations_mol_l"].values()), row[3:7])
            self.assertEqual(r["role"], "development" if row[2] <= 2 else "challenge")
            self.assertEqual(catalog.vector(self.db, sid), list(row[7:]))

    def test_every_pair_matches_the_independent_protocol(self):
        rows = list(self.db.execute("SELECT * FROM samples"))
        seen = set()
        expected = set()
        for q in rows:
            refs = catalog.candidates(self.db, q["id"])
            seen.update((q["id"], ref) for ref in refs)
            for r in rows:
                if r["domain"] != q["domain"]:
                    continue
                if q["domain"] == "reflectance":
                    ok = r["label"] in catalog.KNOWN and q["fold"] != r["fold"]
                else:
                    ok = r["components"] <= 2 and r["label"] != q["label"]
                if ok:
                    expected.add((q["id"], r["id"]))
        self.assertEqual(len(seen), 9818)
        self.assertEqual(seen, expected)
        self.assertEqual(catalog.neighbors(self.db, "r154", 1)[0]["reference_id"], "r120")

    def test_ignores_non_measurements_and_publishes_read_only(self):
        source = json.loads(Path(MINERALS).read_bytes())
        source["cases"] = [{"id": "fake", "actual": "fake", "values": [999]}]
        changed = self.folder / "ignored.json"
        changed.write_text(json.dumps(source), encoding="utf-8")
        other = self.folder / "second.sqlite3"
        catalog.build(changed, Path(WORKBOOK), other)
        self.assertEqual(other.read_bytes(), self.path.read_bytes())
        with self.assertRaises(sqlite3.OperationalError):
            self.db.execute("UPDATE samples SET label='test'")
        with self.assertRaises(FileExistsError):
            catalog.build(changed, Path(WORKBOOK), other)

    def test_csv_sidecar_and_no_overwrite(self):
        out = self.folder / "example.csv"
        catalog.export(self.db, "row-27", out)
        with out.open(newline="", encoding="ascii") as f:
            head, *rows = csv.reader(f)
        self.assertEqual(head, ["wavelength_nm", "absorbance_od"])
        self.assertEqual([float(y) for x, y in rows], catalog.vector(self.db, "row-27"))
        meta = json.loads(out.with_name(out.name + ".source.json").read_bytes())
        self.assertEqual(meta["role"], "challenge")
        self.assertEqual(meta["license"], "CC BY-NC-SA 4.0")
        self.assertEqual(meta["csv_sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            catalog.export(self.db, "row-02", out)
        self.assertEqual(meta["csv_sha256"], hashlib.sha256(out.read_bytes()).hexdigest())

    @unittest.skipUnless(shutil.which("node") and PARSER.exists(), "Requires Node and traces.js")
    def test_all_absorbances_round_trip_through_the_viewer(self):
        paths = []
        for i in range(2, 82):
            path = self.folder / f"row-{i:02d}.csv"
            catalog.export(self.db, path.stem, path)
            paths.append(path)
        script = """
            const {parse}=require(process.argv[1]), fs=require("node:fs");
            const rows=process.argv.slice(2).map(p=>parse(fs.readFileSync(p,"utf8")));
            process.stdout.write(JSON.stringify(rows));
        """
        result = subprocess.run(
            ["node", "-e", script, PARSER, *paths], check=True, capture_output=True
        )
        rows = json.loads(result.stdout)
        self.assertEqual(len(rows), 80)
        for trace, path in zip(rows, paths):
            self.assertEqual((trace["kind"], trace["unit"]), ("absorbance", "OD"))
            expected = self.db.execute(
                "SELECT wavelength_nm, value FROM points WHERE sample_id=? ORDER BY channel",
                (path.stem,),
            )
            self.assertEqual(trace["points"], [list(row) for row in expected])


if __name__ == "__main__":
    unittest.main()
