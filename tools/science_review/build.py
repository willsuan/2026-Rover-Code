"""Build one offline HTML document from local files. No network required."""

import argparse
from contextlib import closing
import json
import math
import re
from pathlib import Path

if __package__:
    from .library import catalog as reference
    from .stream_external import archive as coast
else:
    from library import catalog as reference
    from stream_external import archive as coast

# Hash input measurements and discrete decisions. Floating point fits can
# differ in the last digits between BLAS implementations.
ABSORBANCE_ROWS = {
    "full": "ef0c95155975f8e33dd5705c8a3713800a3bfa194801dd9398eb2dc344057e44",
    "visible": "5f719921f2aaf073055739c0db3f7a081becffe17e0c5271b64b82b10a8f994e",
}
MINERAL_DECISIONS = "295f28733e942a36af7062d08e7be1f6fef06d6fae6a948f0613e30151681314"
WATER_ROWS = "9d3dc2472e8d5e4b7548dd856cc9f804a76b22874f79688f3cd177c9097376fa"
STREAM_ROWS = "76fafd15373c87cadbecdc4676128c1e8b5ff61387c686dbd57e8001d5db43dc"
HERE = Path(__file__).resolve().parent


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate input keys")
    return dict(pairs)


def asset(path, key, schema):
    if path.stat().st_size > 8_000_000:
        raise ValueError("study export too large")
    value = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)
    if value.get(key) != schema:
        raise ValueError(f"Expected {schema} in {path.name}")
    return value


def reference_data(path):
    """Embed a verified snapshot of the two public reference sets, with labels."""
    with closing(reference.connect(path)) as connection:
        connection.execute("PRAGMA trusted_schema = OFF")
        tables = {
            name: [dict(r) for r in connection.execute(f"SELECT * FROM {name} ORDER BY 1,2,3")]
            for name in ("sources", "samples", "axis", "readings", "concentrations")
        }
    # Logical digest instead of a database file checksum for SQLite portability.
    if (
        reference.digest(tables)
        != "e16ff4f5ddc3eda45e2ae4cfdcfaaaab206964ab392a391cc097eccba96a0192"
    ):
        raise ValueError("Expected the reviewed 190-spectrum public catalog")
    sources = {s["domain"]: dict(s, axis=[]) for s in tables["sources"]}
    records = {r["id"]: dict(r, values=[]) for r in tables["samples"]}
    for r in tables["axis"]:
        sources[r["domain"]]["axis"].append(r["wavelength_nm"])
    for r in tables["readings"]:
        records[r["sample_id"]]["values"].append(r["value"])
    for r in tables["concentrations"]:
        records[r["sample_id"]]["concentrations_mol_l"] = {
            metal: r[metal.lower() + "_mol_l"] for metal in reference.METALS
        }
    return {"sources": sources, "records": records}


def coastal_data(path, report):
    """The predictions are refitted in the browser from the Harvard Forest training split."""
    records = coast.records_from_text(coast.verified_text(path))
    rows = [
        {"campaign": name, "station": station, "date": date, "values": values, "lab": carbon}
        for name, station, date, _, values, carbon in records
        if math.isfinite(carbon)
    ]
    if (
        report["external"]["sha256"] != coast.SHA256
        or len(rows) != report["groups"]["All"]["n"]
        or len(records) - len(rows) != report["external"]["missing_doc"]
        or any(
            sum(r["campaign"] == name for r in rows) != report["groups"][name]["n"]
            for name in coast.CAMPAIGNS
        )
    ):
        raise ValueError("Expected the reviewed coastal observations")
    return rows


def build(
    output,
    absorbance=None,
    minerals=None,
    soil=True,
    catalog=None,
    water=None,
    streams=None,
    coastal=None,
):
    if coastal and not streams:
        raise ValueError("Coastal comparison requires the Harvard Forest readings")
    data = {}
    if absorbance:
        study = asset(absorbance, "format", "harvey-absorbance-1")
        if (
            study["source_sha256"]
            != "7cb55f7fe280e73da8ce2ade2b986899f5e620d9a59dd781c4fbf71b79adf347"
        ):
            raise ValueError("Unexpected workbook source")
        for name, channels in [("full", 635), ("visible", 450)]:
            block = study[name]
            if (
                len(block["axis"]) != channels
                or len(block["cases"]) != 30
                or len(block["models"]) != 5
            ):
                raise ValueError("Incomplete study export")
            measured = [{k: c[k] for k in ("id", "actual", "absorbance")} for c in block["cases"]]
            if (
                reference.digest({"axis": block["axis"], "cases": measured})
                != ABSORBANCE_ROWS[name]
            ):
                raise ValueError("Unexpected absorbed-light observations or labels")
            # No prediction lookup in the app. The reader recomputes every case.
            for c in block["cases"]:
                del c["predictions"]
        data["absorbance"] = study
    if minerals:
        measurements = asset(minerals, "format", "mineral-examples-1")
        if measurements["counts"] != {"known": 69, "unknown": 41, "mixture": 416}:
            raise ValueError("Unexpected mineral study counts")
        refs = {k: measurements[k] for k in ("axis", "traces")}
        decisions = [
            dict(
                ids=c["ids"],
                category=c["category"],
                actual=c["actual"],
                id=c["id"],
                labels=[[c[k]["label"], c[k]["accepted"]] for k in ("angle", "ridge", "shape")],
            )
            for c in measurements["cases"]
        ]
        if (
            reference.digest(refs) != reference.USGS_SELECTION
            or reference.digest(decisions) != MINERAL_DECISIONS
        ):
            raise ValueError("Mineral measurements or decisions differ from the study")
        data["minerals"] = measurements
    if catalog:
        data["library"] = reference_data(catalog)
    if water:
        review = asset(HERE / "water_study/summary.json", "schema", "water-transfer-v1")
        points = asset(water, "format", "water-predictions-1")
        if any(points[k] != review[k] for k in ("source", "license", "attribution")):
            raise ValueError("Expected the published Finnish water dataset")
        measures = {
            k: [[r["site"], r["uv"], r["doc"]] for r in points[k]] for k in ("runoff", "porewater")
        }
        if reference.digest(measures) != WATER_ROWS:
            raise ValueError("Water measurements disagree with the paired data")
        sites = {site for group in review["regions"].values() for site in group}
        for trial in review["results"]:
            rows = points[trial["matrix"]]
            key = trial["split"] + "_" + trial["model"]
            if len(rows) != trial["overall"]["n"] or any(r["site"] not in sites for r in rows):
                raise ValueError("Unexpected site or water sample count")
            rmse = math.sqrt(math.fsum((r[key] - r["doc"]) ** 2 for r in rows) / len(rows))
            if abs(rmse - trial["overall"]["rmse"]) > 5.1e-7:
                raise ValueError("Water predictions disagree with the published study summary")
        data["water"] = {"report": review, "points": points}
    if streams:
        readings = asset(streams, "format", "hf459-readings-1")
        if reference.digest(readings) != STREAM_ROWS:
            raise ValueError("Expected the 96 reviewed Harvard Forest records")
        report = asset(HERE / "stream_study/summary.json", "schema", "hf459-transfer-v1")
        if any(readings[k] != report[k] for k in ("attribution", "license", "source")):
            raise ValueError("Expected matching Harvard Forest attribution")
        followup = asset(HERE / "stream_followup/summary.json", "schema", "hf459-zero-v1")
        external = asset(
            HERE / "stream_external/summary.json", "schema", "hf459-coastal-transfer-v1"
        )
        if (
            followup["source"] != report["source"]
            or external["training"]["source"] != report["source"]
        ):
            raise ValueError("Stream comparisons use different training sources")
        data["streams"] = {
            "observations": readings,
            "report": report,
            "followup": followup,
            "external": external,
        }
        if coastal:
            data["streams"]["coastal"] = coastal_data(coastal, external)
    if soil:
        data["soil"] = asset(HERE / "soil_study/summary.json", "schema", "soil-transfer-v1")
        data["soilModels"] = asset(HERE / "soil_models/summary.json", "schema", "soil-models-v1")
    html = (HERE / "index.html").read_text(encoding="utf8")
    html = html.replace(
        '<link rel="stylesheet" href="science.css">',
        "<style>\n" + (HERE / "science.css").read_text(encoding="utf8") + "\n</style>",
    )

    def script(match):
        code = (HERE / match[1]).read_text(encoding="utf8")
        if "</script" in code.lower():
            raise ValueError("Unexpected script terminator")
        return "<script>\n" + code + "\n</script>"

    html = re.sub(r'<script src="([a-z_]+\.js)"></script>', script, html)
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = html.replace(
        'type="application/json">{}</script>', 'type="application/json">' + blob + "</script>"
    )
    html = html.replace("script-src 'self' 'unsafe-inline'", "script-src 'unsafe-inline'")
    html = html.replace("style-src 'self' 'unsafe-inline'", "style-src 'unsafe-inline'")
    if 'src="' in html or blob not in html:
        raise ValueError("Not all resources were assembled")
    if output.suffix.lower() != ".html" or output.resolve() == (HERE / "index.html").resolve():
        raise ValueError("Choose a generated HTML path apart from the source template")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf8")
    print(
        f"Built {output.name} ({len(html.encode('utf8')):,} bytes) with {len(data)} reference studies."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "build/index.html")
    p.add_argument("--minerals", type=Path, help="Measured example export from mineral_study")
    p.add_argument(
        "--absorbance", type=Path, help="Educational example export from absorbance_study"
    )
    p.add_argument("--catalog", type=Path, help="Public SQLite reference catalog")
    p.add_argument(
        "--water", type=Path, help="Paired observations and holdout estimates from water_study"
    )
    p.add_argument("--streams", type=Path, help="Harvard Forest optical export from stream_study")
    p.add_argument(
        "--coastal", type=Path, help="Unchanged coastal CDOM.csv for comparison with --streams"
    )
    p.add_argument("--no-soil", action="store_true", help="Omit the grouped transfer summary")
    args = p.parse_args()
    build(
        args.out,
        args.absorbance,
        args.minerals,
        not args.no_soil,
        args.catalog,
        args.water,
        args.streams,
        args.coastal,
    )
