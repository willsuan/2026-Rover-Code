"""Specimen-held-out mineral references, offline. See PROTOCOL.md for the fixed comparisons."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

SOURCE = "https://doi.org/10.5066/F7RR1WDJ"
CITATION = "Kokaly et al. (2017), USGS Spectral Library Version 7 Data, U.S. Geological Survey."
ARCHIVE_SHA256 = "d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c"
ARCHIVE_BYTES = 21812828
KNOWN = (
    "Actinolite",
    "Almandine",
    "Alunite",
    "Hematite",
    "Jarosite",
    "Kaolinite",
    "Montmorillonite",
    "Muscovite",
    "Olivine",
)
OUTSIDE = (
    "Andradite",
    "Grossular",
    "Halloysite",
    "Illite",
    "Lepidolite",
    "Phlogopite",
    "Quartz",
    "Spessartine",
    "Talc",
    "Goethite",
    "Antigorite",
    "Gypsum",
)
SEGMENTS = {
    "visible": ((420, 780),),
    "near": ((420, 780), (880, 1000)),
    "broad": ((420, 780), (880, 1320), (1500, 1800), (2000, 2400)),
}
STEP = 5
FOLDS = range(1, 6)
METHODS = ("angle", "shape", "ridge")
PREFIX = "ASCIIdata_splib07a/"
MINERALS = PREFIX + "ChapterM_Minerals/splib07a_"
WAVELENGTHS = {
    "BECK": "BECK_Beckman_0.2-3.0_microns",
    "ASD": "ASD_0.35-2.5_microns_2151_ch",
}


@dataclass(frozen=True)
class Record:
    id: str
    name: str
    label: str
    group: str
    sensor: str
    fold: int
    x: np.ndarray
    y: np.ndarray


def specimen(token):
    stem = token.split(".")[0]
    return {
        "MPCMA2-B": "MPCMA2",
        "MPCMA2-C": "MPCMA2",
        "GDS113a": "GDS113",
        "GDS116a": "GDS116",
    }.get(stem, stem)


def order(group):
    return hashlib.sha256(("mineral-fold-1/" + group).encode("ascii")).digest()


def assign(groups):
    folds = {}
    for offset, label in enumerate(KNOWN + OUTSIDE):
        ids = [g for sensor, g in groups if sensor == "BECK" and groups[sensor, g][0] == label]
        for i, group in enumerate(sorted(ids, key=order)):
            folds[group] = 1 + (i + offset) % len(FOLDS)
    for _, group in groups:
        if group not in folds:
            folds[group] = 1 + int.from_bytes(order(group), "big") % len(FOLDS)
    return folds


def read(archive, member):
    header, *body = archive.read(member).decode("ascii").splitlines()
    match = re.fullmatch(r"\s*splib07a Record=([0-9]+):\s*(.+)", header)
    if not match:
        raise ValueError("Unexpected USGS data header")
    return "r" + match[1], " ".join(match[2].split()), np.asarray(body, float)


def load(path):
    """Require the official native ASCII zip. No extraction or network access."""
    path = Path(path)
    if (
        path.stat().st_size != ARCHIVE_BYTES
        or hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256
    ):
        raise ValueError("Expected the original ASCIIdata_splib07a.zip with the documented SHA-256")
    groups = {}
    labels = {}
    records = []
    with ZipFile(path) as archive:
        axes = {
            k: read(archive, PREFIX + "splib07a_Wavelengths_" + v + ".txt")[2] * 1000
            for k, v in WAVELENGTHS.items()
        }
        for name in sorted(archive.namelist()):
            if not name.startswith(MINERALS):
                continue
            parts = name[len(MINERALS) :].split("_")
            if parts[0] not in KNOWN + OUTSIDE or parts[-1] != "AREF.txt":
                continue
            if not re.fullmatch(r"(?:BECK|ASD(?:FR|NG|HR))[ab]", parts[-2]):
                continue
            group = specimen(parts[1])
            if labels.setdefault(group, parts[0]) != parts[0]:
                raise ValueError("Specimen appears in multiple classes")
            sensor = "BECK" if parts[-2].startswith("BECK") else "ASD"
            groups.setdefault((sensor, group), (parts[0], name))
        folds = assign(groups)
        for (sensor, group), (label, member) in groups.items():
            key, title, y = read(archive, member)
            x = axes[sensor]
            if len(x) != len(y) or not title.startswith(label + " "):
                raise ValueError("Inconsistent USGS spectrum")
            records.append(Record(key, title, label, group, sensor, folds[group], x, y))
    counts = Counter((r.sensor, r.label in KNOWN) for r in records)
    if counts != {
        ("BECK", True): 69,
        ("BECK", False): 41,
        ("ASD", True): 20,
        ("ASD", False): 11,
    }:
        raise ValueError("Changed specimen selection")
    if len({r.id for r in records}) != len(records):
        raise ValueError("Duplicate USGS record identifier")
    return records


def grid(window):
    return np.concatenate([np.arange(a, b + 1, STEP) for a, b in SEGMENTS[window]])


def resample(nm, reflectance, window):
    """Linear interpolation on covered wavelengths only. Never join separate segments."""
    x = np.asarray(nm, float)
    y = np.asarray(reflectance, float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Expected one strictly increasing wavelength grid in nm")
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite reflectance")
    valid = y != -1.23e34
    x, y = x[valid], y[valid]
    query = grid(window)
    if len(x) < 2 or query[0] < x[0] or query[-1] > x[-1]:
        return None
    left = np.searchsorted(x, query, side="right") - 1
    right = np.searchsorted(x, query, side="left")
    if np.any(x[right] - x[left] > 30.0):
        return None
    result = np.interp(query, x, y)
    if np.any(result < 0) or not np.any(result > 0):
        return None
    return result


def features(data, window):
    x = np.asarray(data, float)
    if (
        x.ndim != 2
        or not len(x)
        or x.shape[1] != len(grid(window))
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or np.any(x.max(axis=1) <= 0)
    ):
        raise ValueError(
            "Expected positive-energy, nonnegative reference spectra on the selected grid"
        )

    def block(v, floor):
        energy = (v * v).sum(axis=1, keepdims=True)
        return v / np.sqrt(energy + v.shape[1] * floor**2)

    unit = block(x, 0.0)
    relative = x / x.mean(axis=1, keepdims=True)
    curvature = []
    start = 0
    for lo, hi in SEGMENTS[window]:
        stop = start + (hi - lo) // STEP + 1
        segment = relative[:, start:stop]
        curvature.append(segment[:, 4:-4] - 0.5 * (segment[:, :-8] + segment[:, 8:]))
        start = stop
    shape = np.hstack([unit, block(relative - 1, 0.05), block(np.hstack(curvature), 0.01)])
    return unit, shape


def fit_ridge(shape, labels):
    counts = np.bincount(labels, minlength=len(KNOWN))
    if counts.min() < 1:
        raise ValueError("Each class requires training support")
    weights = len(labels) / (len(KNOWN) * counts[labels])
    targets = np.eye(len(KNOWN))[labels] - 1 / len(KNOWN)
    dual = np.linalg.solve(np.dot(shape, shape.T) + np.diag(0.1 / weights), targets)
    return np.dot(shape.T, dual)


def distances(x, ref):
    # Unit-vector chord length orders references exactly like spectral angle.
    d2 = (x * x).sum(axis=1)[:, None] + (ref * ref).sum(axis=1) - np.dot(2 * x, ref.T)
    return np.sqrt(np.maximum(0, d2))


def decisions(train, labels, weights, query):
    chords = distances(query[0], train[0])
    shape = distances(query[1], train[1])
    nearest = np.argsort(chords, axis=1, kind="stable")[:, :2]
    predictions = {
        "angle": (labels[nearest[:, 0]], chords),
        "shape": (labels[np.argmin(shape, axis=1)], shape),
        "ridge": (np.argmax(np.dot(query[1], weights), axis=1), shape),
    }
    result = {}
    for name, (candidate, distance) in predictions.items():
        same = labels == candidate[:, None]
        support = np.min(np.where(same, distance, np.inf), axis=1)
        rival = np.min(np.where(~same, distance, np.inf), axis=1)
        result[name] = candidate, support**2 / np.maximum(1e-12, rival)
    degrees = np.rad2deg(
        2 * np.arcsin(np.clip(np.take_along_axis(chords, nearest, axis=1) / 2, 0, 1))
    )
    return result, nearest, degrees


def calibration(train, labels):
    risks = {m: [] for m in METHODS}
    for i in range(len(labels)):
        mask = np.arange(len(labels)) != i
        inside = tuple(v[mask] for v in train)
        held = tuple(v[i : i + 1] for v in train)
        weights = fit_ridge(inside[1], labels[mask])
        result = decisions(inside, labels[mask], weights, held)[0]
        for name, (_, score) in result.items():
            risks[name].append(float(score[0]))
    rank = math.ceil(0.8 * len(labels)) - 1
    return {name: sorted(values)[rank] for name, values in risks.items()}


class Model:
    def __init__(self, records, data, window):
        if len({r.group for r in records}) != len(records):
            raise ValueError("Duplicate training specimen")
        self.records = tuple(records)
        self.window = window
        self.labels = np.array([KNOWN.index(r.label) for r in records])
        self.train = features(data, window)
        self.thresholds = calibration(self.train, self.labels)
        self.weights = fit_ridge(self.train[1], self.labels)

    def predict(self, data):
        result, refs, deg = decisions(
            self.train, self.labels, self.weights, features(data, self.window)
        )
        rows = []
        for i, indices in enumerate(refs):
            row = dict(
                neighbors=[
                    dict(id=self.records[j].id, angleDeg=round(float(deg[i, k]), 6))
                    for k, j in enumerate(indices)
                ]
            )
            for name, (classes, scores) in result.items():
                threshold = self.thresholds[name]
                score = float(scores[i])
                row[name] = dict(
                    label=KNOWN[classes[i]],
                    score=score,
                    threshold=threshold,
                    accepted=score <= threshold,
                )
            rows.append(row)
        return rows


def fit_fold(records, fold, window, exclude=()):
    if fold not in FOLDS:
        raise ValueError("Expected a test fold in 1..5")
    excluded = set(exclude)
    training, data = [], []
    for record in records:
        if (
            record.sensor != "BECK"
            or record.label not in KNOWN
            or record.fold == fold
            or record.group in excluded
        ):
            continue
        value = resample(record.x, record.y, window)
        if value is not None:
            training.append(record)
            data.append(value)
    return Model(training, data, window)


CATEGORIES = ("known", "unknown", "mixture", "asd_known", "asd_unknown")


def category(record):
    source = "asd_" if record.sensor == "ASD" else ""
    return source + ("known" if record.label in KNOWN else "unknown")


def cases_for(records, data, model, fold):
    held = [r for r in records if r.fold == fold and data[r.id] is not None]
    training = {r.group for r in model.records}
    if training.intersection(r.group for r in held):
        raise ValueError("Specimen in both training and test")
    sources = [(category(r), (r,)) for r in held]
    singles = [r for r in held if category(r) == "known"]
    sources.extend(("mixture", (a, b)) for a, b in combinations(singles, 2) if a.label != b.label)
    query = [np.mean([data[r.id] for r in items], axis=0) for _, items in sources]
    result = model.predict(query)
    rows = []
    if len(result) != len(sources):
        raise ValueError("Incomplete prediction batch")
    for (kind, items), prediction in zip(sources, result):
        ids = [r.id for r in items]
        rows.append(
            dict(
                id=f"f{fold}-" + "-".join(ids),
                category=kind,
                actual=" + ".join(r.label for r in items),
                fold=fold,
                ids=ids,
                **prediction,
            )
        )
    return rows


def correct(row, method):
    return row[method]["label"] == row["actual"]


def summary(rows, method, labeled):
    accepted = [row for row in rows if row[method]["accepted"]]
    counts = dict(usable=len(rows), accepted=len(accepted), rejected=len(rows) - len(accepted))
    if labeled:
        totals = Counter(row["actual"] for row in rows)
        successes = Counter(row["actual"] for row in rows if correct(row, method))
        right = sum(correct(row, method) for row in accepted)
        counts.update(
            correct=sum(successes.values()),
            balanced_accuracy=round(
                float(np.mean([successes[k] / n for k, n in totals.items()])), 6
            ),
            accepted_correct=right,
            accepted_wrong=len(accepted) - right,
        )
    return counts


def paired(rows, baseline):
    wins = sum(correct(r, "ridge") and not correct(r, baseline) for r in rows)
    losses = sum(correct(r, baseline) and not correct(r, "ridge") for r in rows)
    return dict(
        ridge_only=wins,
        baseline_only=losses,
        same_correctness=len(rows) - wins - losses,
    )


def evaluate(records, window):
    data = {r.id: resample(r.x, r.y, window) for r in records}
    unavailable = Counter(category(r) for r in records if data[r.id] is None)
    folds = []
    all_rows = []
    for fold in FOLDS:
        model = fit_fold(records, fold, window)
        cases = cases_for(records, data, model, fold)
        test = [r for r in cases if r["category"] == "known"]
        folds.append(
            dict(
                fold=fold,
                references=len(model.records),
                thresholds={k: round(v, 9) for k, v in model.thresholds.items()},
                known={m: summary(test, m, True) for m in METHODS},
            )
        )
        all_rows.extend(cases)
    groups = {k: [r for r in all_rows if r["category"] == k] for k in CATEGORIES}
    metrics = dict(
        segments_nm=SEGMENTS[window],
        step_nm=STEP,
        bands=len(grid(window)),
        unavailable={k: unavailable[k] for k in CATEGORIES if k != "mixture"},
        folds=folds,
        totals={
            name: {m: summary(rows, m, name in ("known", "asd_known")) for m in METHODS}
            for name, rows in groups.items()
        },
        paired_known={m: paired(groups["known"], m) for m in ("angle", "shape")},
        classes={},
    )
    for label in KNOWN + OUTSIDE:
        rows = [
            r for r in all_rows if r["category"] in ("known", "unknown") and r["actual"] == label
        ]
        metrics["classes"][label] = {m: summary(rows, m, label in KNOWN) for m in METHODS}
    if window != "visible":
        return metrics, None
    cases = [r for r in all_rows if r["category"] in ("known", "unknown", "mixture")]
    examples = dict(
        format="mineral-examples-1",
        citation=CITATION,
        sourceUrl=SOURCE,
        license="CC0 1.0",
        axis=grid(window).tolist(),
        traces={
            r.id: dict(
                label=r.label,
                group=r.group,
                name=r.name,
                fold=r.fold,
                values=data[r.id].round(6).tolist(),
            )
            for r in records
            if r.sensor == "BECK" and data[r.id] is not None
        },
        cases=cases,
        counts={k: len(groups[k]) for k in ("known", "unknown", "mixture")},
    )
    return metrics, examples


def run(path):
    records = load(path)
    report = dict(
        format="mineral-study-1",
        citation=CITATION,
        sourceUrl=SOURCE,
        license="CC0 1.0",
        archive_sha256=ARCHIVE_SHA256,
        known=list(KNOWN),
        outside=list(OUTSIDE),
        windows={},
    )
    examples = None
    for window in SEGMENTS:
        metrics, visible = evaluate(records, window)
        report["windows"][window] = metrics
        if visible is not None:
            examples = visible
    return report, examples


def encode(value, pretty=False):
    kwargs = {"indent": 2} if pretty else {"separators": (",", ":")}
    return (json.dumps(value, allow_nan=False, sort_keys=True, **kwargs) + "\n").encode("ascii")


def save(path, contents):
    with path.open("xb") as f:
        f.write(contents)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Path to the original ASCIIdata_splib07a.zip")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", type=Path, help="Check aggregate counts and rounded statistics")
    mode.add_argument("--write", type=Path, help="Write metrics to a fresh path")
    p.add_argument(
        "--examples",
        type=Path,
        help="Optionally export the visible test examples to a new file",
    )
    args = p.parse_args()
    report, examples = run(args.archive)
    data = encode(report, pretty=True)
    if args.verify:
        if args.verify.read_bytes() != data:
            raise SystemExit("Aggregate results differ from the saved study")
        print("Verified", hashlib.sha256(data).hexdigest())
    else:
        save(args.write, data)
        print("Saved", hashlib.sha256(data).hexdigest())
    if args.examples:
        ui = encode(examples)
        save(args.examples, ui)
        print("Examples", examples["counts"], hashlib.sha256(ui).hexdigest())
    for window, metrics in report["windows"].items():
        print(window, "balanced accuracy on available known groups")
        for k, v in metrics["totals"]["known"].items():
            print(f"  {k:6} {v['balanced_accuracy']:6.1%}   correct {v['correct']}/{v['usable']}")


if __name__ == "__main__":
    main()
