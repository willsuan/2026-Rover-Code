"""Grouped transfer of a single laboratory optical variable to a DOC estimate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


SOURCE = "https://doi.org/10.5281/zenodo.23101954"
ATTRIBUTION = "Päkkilä, Kareksela, Menberu, Irannezhad, Marttila & Ronkanen (2026)"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
WORKBOOK = "c7412e297cafbe92a435c8149119066768ec79efe2d419b6a48b8e516ba5d5a7"
METADATA = "a5983cbcc2edf2590877a01cb99d85e27a8ffc63da2f23bfff9827e91ec13de5"
REGIONS = {
    "central": ("S3", "SC3", "F1", "F2", "FC1", "F11/1"),
    "north": ("F5", "FC5"),
}
REGION = {key: region for region, keys in REGIONS.items() for key in keys}
SOURCES = {"runoff": "r", "porewater": "p"}


@dataclass(frozen=True)
class Observations:
    sites: np.ndarray
    uv: np.ndarray
    doc: np.ndarray


def checked(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("expected the original Zenodo 23101954 files")
    return payload


def select(rows, matrix):
    """Use only the paired columns for one matrix. Never use SUVA or iron."""
    prefix = SOURCES[matrix]
    seen, pairs = set(), []
    counts = dict(both_missing=0, uv_missing=0, doc_missing=0, zero_uv=0)
    for row in rows:
        site, date = row["site"], row["date"]
        if site not in REGION or not isinstance(date, datetime) or (site, date) in seen:
            raise ValueError("invalid or duplicate site/date")
        seen.add((site, date))
        uv, doc = row[prefix + "_ABS_254_nm"], row[prefix + "_DOC_mg_l"]
        if uv is None or doc is None:
            if uv is None and doc is None:
                counts["both_missing"] += 1
            else:
                counts["uv_missing" if uv is None else "doc_missing"] += 1
            continue
        if not all(type(v) in (float, int) and np.isfinite(v) and v >= 0 for v in (uv, doc)):
            raise ValueError("invalid paired observation")
        if uv == 0:
            counts["zero_uv"] += 1
            continue
        pairs.append((site, date.date().isoformat(), uv, doc))
    if not pairs:
        raise ValueError("empty set of positive UV pairs")
    sites, dates, uv, doc = zip(*pairs)
    data = Observations(np.asarray(sites), np.asarray(uv, float), np.asarray(doc, float))
    audit = dict(
        source_rows=len(seen),
        excluded=counts,
        retained=len(pairs),
        sites=len(set(sites)),
        date_min=min(dates),
        date_max=max(dates),
        after_2020=sum(d >= "2021" for d in dates),
        uv_range=[min(uv), max(uv)],
        doc_range=[min(doc), max(doc)],
    )
    return data, audit


def load(directory: Path):
    from openpyxl import load_workbook

    meta = checked(directory / "Water_quality_Metadata.txt", METADATA).decode("utf-8")
    for prefix in SOURCES.values():
        for column, unit in [("_ABS_254_nm", "(1/cm)"), ("_DOC_mg_l", "(mg/l)")]:
            if not any(
                line.startswith(prefix + column) and unit in line for line in meta.splitlines()
            ):
                raise ValueError("unknown source units")
    content = checked(directory / "Water_quality.xlsx", WORKBOOK)
    # Read stored values only. No spreadsheet formulas are evaluated.
    book = load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        iterator = book["Sheet1"].iter_rows(values_only=True)
        headers = next(iterator)
        rows = [dict(zip(headers, row, strict=True)) for row in iterator]
    finally:
        book.close()
    if len(rows) != 717:
        raise ValueError("unexpected row count")
    return {kind: select(rows, kind) for kind in SOURCES}


def isotonic(x, y, query):
    """Least squares nondecreasing fit with weighted ties and linear interpolation."""
    unique, indices, n = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(indices, weights=y)
    blocks = []
    for total, count in zip(sums, n):
        blocks.append((total, count, 1))
        while len(blocks) > 1:
            left, right = blocks[-2:]
            if left[0] * right[1] <= right[0] * left[1]:
                break
            blocks[-2:] = [tuple(a + b for a, b in zip(left, right))]
    fitted = np.concatenate([np.full(width, total / count) for total, count, width in blocks])
    return np.interp(query, unique, fitted)


def predict(x, y, query):
    """A single explanatory band with no other sample attributes."""
    centered = x - x.mean()
    if centered @ centered <= 0:
        raise ValueError("training band lacks variation")
    slope = (centered @ (y - y.mean())) / (centered @ centered)
    return dict(
        mean=np.full(len(query), y.mean()),
        linear=y.mean() + slope * (query - x.mean()),
        isotonic=isotonic(x, y, query),
    )


def metrics(truth, predicted, outside):
    if len(truth) == 0 or truth.shape != predicted.shape or truth.shape != outside.shape:
        raise ValueError("metric arrays must align")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("nonfinite value")
    err = predicted - truth
    variance = np.sum((truth - truth.mean()) ** 2)
    return dict(
        n=len(err),
        outside_range=int(outside.sum()),
        rmse=round(float(np.sqrt(np.mean(err**2))), 6),
        mae=round(float(np.mean(np.abs(err))), 6),
        bias=round(float(err.mean()), 6),
        r2=round(float(1 - np.sum(err**2) / variance), 6) if variance else None,
        worst_abs_error=round(float(np.max(np.abs(err))), 6),
    )


def groups(sites, split):
    if split == "site":
        return sites
    if split == "region":
        return np.array([REGION[site] for site in sites])
    raise ValueError("unsupported split")


def predictions(data, split):
    labels = groups(data.sites, split)
    folds = np.unique(labels)
    if len(folds) < 2:
        raise ValueError("need at least two test groups")
    output = {model: np.full(len(labels), np.nan) for model in ("mean", "linear", "isotonic")}
    outside = np.zeros(len(labels), dtype=bool)
    for label in folds:
        test = labels == label
        x, y, query = data.uv[~test], data.doc[~test], data.uv[test]
        outside[test] = (query < x.min()) | (query > x.max())
        for model, values in predict(x, y, query).items():
            output[model][test] = values
    return labels, outside, output


def holdout(data, split):
    labels, outside, output = predictions(data, split)
    for model, values in output.items():
        by_group = {}
        for label in np.unique(labels):
            take = labels == label
            by_group[str(label)] = metrics(data.doc[take], values[take], outside[take])
        yield dict(
            split=split,
            model=model,
            overall=metrics(data.doc, values, outside),
            groups=by_group,
        )


def evaluate(directory):
    data = load(directory)
    results = [
        dict(matrix=matrix, **result)
        for matrix, (samples, _) in data.items()
        for split in ("site", "region")
        for result in holdout(samples, split)
    ]
    return dict(
        schema="water-transfer-v1",
        source=SOURCE,
        paper="https://doi.org/10.1016/j.ecoleng.2026.107953",
        attribution=ATTRIBUTION,
        license=LICENSE,
        changes="Paired positive UV254 with reported DOC and computed grouped test scores.",
        target="Dissolved organic carbon",
        units="mg/L",
        wavelength_nm=254,
        optical_units="cm^-1",
        bias="prediction minus reference",
        regions=REGIONS,
        selection={matrix: audit for matrix, (_, audit) in data.items()},
        results=results,
    )


def render(directory):
    return json.dumps(evaluate(directory), indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def examples(data):
    report = dict(
        format="water-predictions-1",
        source=SOURCE,
        attribution=ATTRIBUTION,
        license=LICENSE,
        changes="Selected positive UV254 pairs and added held-out DOC predictions.",
    )
    for matrix, (obs, _) in data.items():
        points = [
            dict(site=str(site), uv=float(uv), doc=float(doc))
            for site, uv, doc in zip(obs.sites, obs.uv, obs.doc, strict=True)
        ]
        for split in ("site", "region"):
            _, _, output = predictions(obs, split)
            for model, values in output.items():
                for point, value in zip(points, values, strict=True):
                    point[f"{split}_{model}"] = float(value)
        report[matrix] = points
    return report


def check_examples(points, summary):
    """Rebuild all scores from the serialized observations and predictions."""
    for result in summary["results"]:
        rows = points[result["matrix"]]
        split = result["split"]
        key = f"{split}_{result['model']}"
        labels = groups(np.array([row["site"] for row in rows]), split)
        uv = np.array([row["uv"] for row in rows])
        doc = np.array([row["doc"] for row in rows])
        values = np.array([row[key] for row in rows])
        outside = np.zeros(len(rows), dtype=bool)
        if set(labels) != set(result["groups"]):
            raise ValueError(f"{key} groups differ")
        for group, saved in result["groups"].items():
            mask = labels == group
            train = uv[~mask]
            outside[mask] = (uv[mask] < min(train)) | (uv[mask] > max(train))
            if metrics(doc[mask], values[mask], outside[mask]) != saved:
                raise ValueError(f"{key} scores for {group} differ")
        if metrics(doc, values, outside) != result["overall"]:
            raise ValueError(f"{key} pooled scores differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with the two Zenodo files")
    parser.add_argument("--check", action="store_true", help="audit the saved metrics")
    parser.add_argument(
        "--examples",
        type=Path,
        help="write full-precision held-out points to a new JSON file",
    )
    args = parser.parse_args()
    report = render(args.directory)
    if args.check:
        if report != Path(__file__).with_name("summary.json").read_text(encoding="utf-8"):
            parser.exit(1, "Saved water scores differ from the local recomputation.\n")
        print("All group counts, exclusions and scores match.")
    else:
        print(report, end="")
    if args.examples:
        points = json.dumps(
            examples(load(args.directory)),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        check_examples(json.loads(points), json.loads(report))
        with args.examples.open("x", encoding="utf-8") as handle:
            handle.write(points + "\n")
