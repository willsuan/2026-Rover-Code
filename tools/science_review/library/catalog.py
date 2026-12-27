"""Build and inspect a local, provenance-preserving spectroscopy reference catalog."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


SCHEMA = Path(__file__).with_name("schema.sql")
USGS_ARCHIVE = "d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c"
USGS_SELECTION = "ef089aa92a2c0ab8a90195ea0467adc8f472b516e2f8d5075d84c1e160cbd98a"
HARVEY_WORKBOOK = "7cb55f7fe280e73da8ce2ade2b986899f5e620d9a59dd781c4fbf71b79adf347"
HARVEY_URL = (
    "https://chem.libretexts.org/Ancillary_Materials/Worksheets/"
    "Worksheets%3A_Analytical_Chemistry_II/Spectral_Data_Set_with_Suggested_Uses"
)
KNOWN = frozenset(
    "Actinolite Almandine Alunite Hematite Jarosite Kaolinite "
    "Montmorillonite Muscovite Olivine".split()
)
METALS = ("Cu", "Co", "Cr", "Ni")


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def add_axis(db, domain, nm):
    if not all(math.isfinite(x) and x > 0 for x in nm) or any(a >= b for a, b in zip(nm, nm[1:])):
        raise ValueError("Expected positive, strictly increasing wavelengths")
    db.executemany("INSERT INTO axis VALUES (?, ?, ?)", ((domain, i, x) for i, x in enumerate(nm)))


def add_trace(db, sample, values, count):
    if len(values) != count or not all(math.isfinite(y) for y in values):
        raise ValueError("Missing or invalid reading")
    db.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?)", sample)
    db.executemany(
        "INSERT INTO readings VALUES (?, ?, ?, ?)",
        ((sample[0], sample[1], i, y) for i, y in enumerate(values)),
    )


def load_minerals(db, path):
    raw = json.loads(path.read_bytes())
    # Only these fields are inputs. Neither predictions nor blend cases are used.
    selected = {key: raw[key] for key in ("axis", "traces")}
    if digest(selected) != USGS_SELECTION:
        raise ValueError("Expected the pinned visible USGS axis and measured traces")
    db.execute(
        "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "reflectance",
            "fraction",
            "nm",
            "Beckman",
            "Kokaly et al. (2017), USGS Spectral Library Version 7 Data, U.S. Geological Survey.",
            "https://doi.org/10.5066/F7RR1WDJ",
            "CC0 1.0",
            "https://creativecommons.org/publicdomain/zero/1.0/",
            USGS_ARCHIVE,
            USGS_SELECTION,
            "ASCIIdata_splib07a.zip via mineral_study/study.py. Chapter M measured AREF "
            "specimens interpolated to 420–780 nm every 5 nm and rounded to six decimals. "
            "Catalog names are reference labels. Outside classes are evaluation only.",
        ),
    )
    add_axis(db, "reflectance", selected["axis"])
    for sid, t in sorted(selected["traces"].items()):
        role = "known" if t["label"] in KNOWN else "outside"
        sample = (sid, "reflectance", t["name"], t["group"], t["label"], role, t["fold"], None)
        add_trace(db, sample, t["values"], len(selected["axis"]))


def load_absorbance(db, path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HARVEY_WORKBOOK:
        raise ValueError("Expected Harvey's original revision 1 workbook")
    from openpyxl import load_workbook

    with closing(load_workbook(io.BytesIO(data), read_only=True, data_only=True)) as book:
        rows = list(book["allSpec"].values)
    header = ("sample", "analytes", "dimensions") + tuple("conc" + k for k in METALS)
    if len(rows) != 81 or len(rows[0]) != 642 or rows[0][:7] != header:
        raise ValueError("Unexpected allSpec schema")
    db.execute(
        "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "absorbance",
            "OD",
            "nm",
            "Vernier SpectroVis Plus",
            "David Harvey (PITTCON 2018), Spectral Data Set with Suggested Uses, ASDL / Chemistry LibreTexts.",
            HARVEY_URL,
            "CC BY-NC-SA 4.0",
            "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            HARVEY_WORKBOOK,
            digest(rows),
            "Activity_Harvey_Spectral_Data_Set.xlsx, allSpec. Seven metadata columns, "
            "H:XR preserved numerically in original order. Concentrations in mol/L. "
            "Reformatted in SQLite with sample IDs based on worksheet rows and new role labels. "
            "License as stated by LibreTexts. Educational data, separate from the software.",
        ),
    )
    add_axis(db, "absorbance", rows[0][7:])
    for row_number, row in enumerate(rows[1:], 2):
        name, label, count, *targets = row[:7]
        sid = f"row-{row_number:02d}"
        if count != sum(v > 0 for v in targets) or any(
            (metal in label) != (v > 0) for metal, v in zip(METALS, targets)
        ):
            raise ValueError(f"Label mismatch in {sid}")
        role = "development" if count <= 2 else "challenge"
        sample = (sid, "absorbance", name, label, label, role, None, count)
        add_trace(db, sample, row[7:], 635)
        db.execute(
            "INSERT INTO concentrations VALUES (?, 'absorbance', ?, ?, ?, ?)", (sid, *targets)
        )


def build(minerals, workbook, out):
    # Build in isolation and publish only a complete, checked database to a fresh path.
    with TemporaryDirectory(dir=out.parent) as temporary:
        pending = Path(temporary) / "catalog.sqlite3"
        with closing(sqlite3.connect(pending)) as db:
            db.executescript(SCHEMA.read_text(encoding="utf-8"))
            with db:
                load_minerals(db, minerals)
                load_absorbance(db, workbook)
            roles = Counter(r[0] for r in db.execute("SELECT role FROM samples"))
            if roles != {"known": 69, "outside": 41, "development": 50, "challenge": 30}:
                raise ValueError("Unexpected reference roles")
            if db.execute("PRAGMA foreign_key_check").fetchone() or (
                db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
            ):
                raise ValueError("Catalog checks failed")
        os.link(pending, out)


def connect(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
        db.close()
        raise ValueError("Expected version 1 reference catalog")
    return db


def summary(db):
    return [
        dict(r)
        for r in db.execute("""
        SELECT domain, unit, role, count(*) AS samples, count(DISTINCT group_id) AS groups,
               channels, first_nm, last_nm, channels * count(*) AS readings
        FROM samples JOIN sources USING(domain)
        JOIN (SELECT domain, count(*) AS channels, min(wavelength_nm) AS first_nm,
                     max(wavelength_nm) AS last_nm FROM axis GROUP BY domain) USING(domain)
        GROUP BY domain, role ORDER BY domain, role
    """)
    ]


def get_record(db, sid):
    row = db.execute(
        "SELECT * FROM samples JOIN sources USING(domain) WHERE id=?", (sid,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown sample {sid!r}")
    record = dict(row)
    if row["domain"] == "absorbance":
        targets = db.execute(
            "SELECT cu_mol_l, co_mol_l, cr_mol_l, ni_mol_l FROM concentrations WHERE sample_id=?",
            (sid,),
        ).fetchone()
        record["concentrations_mol_l"] = dict(zip(METALS, targets))
    return record


def candidates(db, sid):
    return [
        r[0]
        for r in db.execute(
            "SELECT reference_id FROM eligible_pairs WHERE query_id=? ORDER BY reference_id", (sid,)
        )
    ]


def vector(db, sid):
    return [
        r[0]
        for r in db.execute("SELECT value FROM readings WHERE sample_id=? ORDER BY channel", (sid,))
    ]


def angle(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Incompatible grid")
    norm = math.hypot(*a) * math.hypot(*b)
    if not norm:
        raise ValueError("Undefined angle for a zero trace")
    cosine = math.fsum(x * y for x, y in zip(a, b)) / norm
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def neighbors(db, sid, limit=3, reference=None):
    """Angle rankings only. All candidate filtering precedes value comparison."""
    ids = candidates(db, sid)
    if not ids:
        raise ValueError("Unknown query or no eligible references")
    if reference is not None:
        if reference not in ids:
            raise ValueError("Ineligible reference. Check the domain, role, fold and group.")
        ids = [reference]
    if limit <= 0:
        raise ValueError("Use a positive limit")
    query = vector(db, sid)
    ranking = sorted((angle(query, vector(db, ref)), ref) for ref in ids)
    return [{"reference_id": ref, "angle_degrees": degrees} for degrees, ref in ranking[:limit]]


def export(db, sid, out):
    record = get_record(db, sid)
    if record["domain"] != "absorbance":
        raise ValueError("Only absorbance has a compatible CSV format in this catalog")
    rows = db.execute(
        "SELECT wavelength_nm, value FROM points WHERE sample_id=? ORDER BY channel", (sid,)
    ).fetchall()
    if len(rows) != 635:
        raise ValueError("Incomplete absorbance trace")
    meta = out.with_name(out.name + ".source.json")
    record["export"] = "One worksheet row transposed to wavelength_nm,absorbance_od. No scaling."
    with TemporaryDirectory(dir=out.parent) as temporary:
        csv_path = Path(temporary) / "trace.csv"
        with csv_path.open("w", newline="", encoding="ascii") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(("wavelength_nm", "absorbance_od"))
            writer.writerows(rows)
        record["csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        with meta.open("x", encoding="utf-8") as fp:
            json.dump(record, fp, indent=2, ensure_ascii=False, allow_nan=False)
            fp.write("\n")
        try:
            os.link(csv_path, out)
        except OSError:
            meta.unlink()
            raise
    return {"csv": str(out), "attribution_and_labels": str(meta)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    make = sub.add_parser("build", help="write a new .sqlite3 file from the two verified inputs")
    make.add_argument("minerals", type=Path)
    make.add_argument("workbook", type=Path)
    for command in ("build", "summary", "list", "show", "nearest", "compare", "export"):
        p = make if command == "build" else sub.add_parser(command)
        p.add_argument("database", type=Path)
        if command == "list":
            p.add_argument("domain", choices=("reflectance", "absorbance"))
        if command in ("show", "nearest", "compare", "export"):
            p.add_argument("sample", help="r154 or row-27, for example")
        if command == "nearest":
            p.add_argument("--limit", type=int, default=3)
        if command == "compare":
            p.add_argument("reference", help="must be eligible for this query")
        if command == "export":
            p.add_argument("out", type=Path)
    args = cli.parse_args()
    try:
        if args.action == "build":
            build(args.minerals, args.workbook, args.database)
        with closing(connect(args.database)) as db:
            if args.action in ("build", "summary"):
                result = summary(db)
            elif args.action == "list":
                result = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM samples WHERE domain=? ORDER BY id", (args.domain,)
                    )
                ]
            elif args.action == "show":
                result = get_record(db, args.sample)
            elif args.action == "nearest":
                result = neighbors(db, args.sample, args.limit)
            elif args.action == "compare":
                result = neighbors(db, args.sample, reference=args.reference)
            elif args.action == "export":
                result = export(db, args.sample, args.out)
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, KeyError, sqlite3.Error, ImportError) as err:
        cli.error(str(err))


if __name__ == "__main__":
    main()
