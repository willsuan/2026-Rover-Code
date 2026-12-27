"""Build two blind forms, separate optional advice and a coordinator score page.

Standard library only. All observations and fitted estimates must come from the
reviewed HF459 study. Neither HTML form contains held-out labels or predictions.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
VERSION = "hf459-readers-1"
SOURCE = "76fafd15373c87cadbecdc4676128c1e8b5ff61387c686dbd57e8001d5db43dc"
EXPECTED = "273d15002a536e634de14ccd035bc943be59d9f1457a6a204ddfb86304e5fd5d"
SETS = {"A": ("al", "au"), "B": ("nb",)}


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def read(source, estimates):
    raw = json.loads(source.read_text(encoding="utf8"))
    if digest(raw) != SOURCE:
        raise ValueError("Expected the reviewed HF459 v1 stream export")
    records = {(r["station"], r["date"]): r for r in raw["rows"]}
    targets = {key for key in records if key[1] >= "2025-01-01"}
    scores = {}
    with estimates.open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != "new_brook_2025":
                continue
            key = (row["station"], row["date"])
            if key not in targets or key in scores or float(row["doc_mg_l"]) != records[key]["lab"]:
                raise ValueError("Ambiguous or incorrect scored observation")
            scores[key] = [round(float(row[f]), 6) for f in ("pls2", "uv254")]
    ordered = sorted((*k, *v) for k, v in scores.items())
    if targets != set(scores) or digest(ordered) != EXPECTED:
        raise ValueError("Expected original held-out PLS and 254 nm fits")
    return records, scores


def assemble(source, estimates):
    all_rows, scores = read(source, estimates)
    forms = {}
    guide = {}
    for code, stations in SETS.items():
        references = [
            {"values": r["values"], "lab": r["lab"]}
            for (s, d), r in all_rows.items()
            if d < "2025-01-01" and s not in stations
        ]
        query = {}
        truth = {}
        # IDs and order are independent of the lab measurement. Hashing here is
        # only a deterministic shuffle. The underlying records are public.
        for key in sorted((k for k in scores if k[0] in stations), key=digest):
            record = all_rows[key]
            identifier = code + digest(["case", *key])[:7]
            query[identifier] = {"values": record["values"], "stratum": stations.index(key[0])}
            truth[identifier] = {
                "lab": record["lab"],
                "pls": scores[key][0],
                "uv": scores[key][1],
                "stratum": stations.index(key[0]),
                "station": key[0],
                "date": key[1],
            }
        if len(query) != 8 * len(stations) or len(references) != 24 * (3 - len(stations)):
            raise ValueError("Incomplete bank")
        forms[code] = {
            "id": code,
            "cases": query,
            "references": sorted(references, key=lambda r: r["lab"]),
        }
        guide[code] = {"id": code, "cases": truth}
    return forms, guide


def page(title, data, dependencies, expected=None):
    def content(path):
        return (HERE / path).read_text(encoding="utf8")

    script = "\n".join(content(f) for f in ["core.js", *dependencies])
    if "</script" in script.lower():
        raise ValueError("Unexpected script terminator")
    blob = encode({"study": VERSION, "forms": data, "expected": expected})
    return Template(content("shell.html")).substitute(
        title=title, styles=content("study.css"), data=blob, scripts=script
    )


def build(source, estimates, directory):
    forms, guide = assemble(source, estimates)
    reader = ["../plot_math.js", "../charts.js", "reader.js"]
    files = {"Score.html": page("Compare readings", guide, ["score.js"])}
    for k, v in forms.items():
        checks = {
            case: sha256(f"{case} {row['pls']:.6f}".encode()).hexdigest()
            for case, row in guide[k]["cases"].items()
        }
        files[f"Reader-{k}.html"] = page("Reader " + k, {k: v}, reader, checks)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in files):
        raise FileExistsError("Use a fresh folder. Existing files are preserved.")
    for name, body in files.items():
        with (directory / name).open("x", encoding="utf8", newline="") as fh:
            fh.write(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("readings", type=Path)
    p.add_argument("estimates", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    build(args.readings, args.estimates, args.directory)
    print("Built two separate forms and a coordinator page for advice and scoring.")
