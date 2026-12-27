"""Offline ranking experiment on USGS mineral reflectances. No device access."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, groupby
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c"
CHAPTER = "ASCIIdata_splib07a/"
WINDOWS = {"visible": (420, 780), "broad": (420, 2400), "infrared": (1000, 2400)}
METHODS = ("angle", "pursuit", "local_angle", "local_pursuit")
BUDGET = 3


@dataclass(frozen=True)
class Reference:
    record: int
    mineral: str
    title: str
    y: np.ndarray


def cases():
    with (HERE / "cases.csv").open(encoding="ascii", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for column in ("id", "record"):
        if len({row[column] for row in rows}) != len(rows):
            raise ValueError("duplicate case")
    return rows


def _spectrum(archive, member):
    header, values = archive.read(member).split(b"\n", 1)
    match = re.fullmatch(rb"\s*splib07a Record=\s*(\d+):\s*(.*)", header)
    if not match:
        raise ValueError("unexpected USGS header")
    return (
        int(match[1]),
        match[2].decode("ascii").strip(),
        np.fromstring(values, dtype=float, sep=" "),
    )


def load(path, rows):
    """Read only the native instrument axes and Chapter M and S AREF records."""
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("expected the original ASCIIdata_splib07a.zip")
    selected = {int(row["record"]): row for row in rows}
    axes, queries = {}, {}
    references = {"BECK": [], "ASDFR": []}
    with ZipFile(path) as archive:
        for sensor, prefix in [("BECK", "BECK"), ("ASDFR", "ASD")]:
            (member,) = (
                name
                for name in archive.namelist()
                if name.startswith(CHAPTER + "splib07a_Wavelengths_" + prefix + "_")
            )
            _, _, microns = _spectrum(archive, member)
            x = np.round(1000 * microns, 3)
            if not np.all(np.diff(x) > 0):
                raise ValueError("non-increasing wavelength axis")
            axes[sensor] = x
        for member in sorted(archive.namelist()):
            match = re.fullmatch(
                CHAPTER
                + r"(ChapterM_Minerals|ChapterS_SoilsAndMixtures)/splib07a_(.+)_(BECK|ASDFR)[ab]_AREF\.txt",
                member,
            )
            if not match:
                continue
            chapter, title, sensor = match.groups()
            record, header, y = _spectrum(archive, member)
            x = axes[sensor]
            if y.shape != x.shape or not re.search(rf"\b{sensor}[ab] AREF$", header):
                raise ValueError("inconsistent instrument or channel count")
            if chapter == "ChapterM_Minerals":
                # Freeze the dictionary across windows. Discard missing references.
                band = (x >= 420) & (x <= 2400)
                if np.all(np.isfinite(y[band]) & (y[band] > 0)):
                    label = title.split("_")[0]
                    if label == "Clinochlore":
                        label = "Chlorite"
                    references[sensor].append(Reference(record, label, title, y))
            elif record in selected:
                row = selected[record]
                if record in queries or row["sensor"] != sensor or row["id"] not in header.split():
                    raise ValueError("unexpected query identity")
                queries[record] = y
    if set(queries) != set(selected):
        raise ValueError("missing benchmark records")
    return axes, references, queries


def without_relatives(refs, rows):
    """One fixed exclusion list per cohort, never conditional on a query."""
    excluded = {code.lower() for row in rows for code in row["linked_samples"].split()}
    return [r for r in refs if not excluded.intersection(re.split(r"[_.]", r.title.lower()))]


def features(x, values, local):
    """Unit vectors with native channel widths. The rows are independent."""
    widths = np.gradient(x)
    if local:
        # Weighted moving mean over ±40 nm, truncated at the two window edges.
        left = np.searchsorted(x, x - 40)
        right = np.searchsorted(x, x + 40, side="right")
        sums = np.cumsum(values * widths, axis=1)
        sums = np.pad(sums, ((0, 0), (1, 0)))
        sizes = np.r_[0, np.cumsum(widths)]
        values = values - (sums[:, right] - sums[:, left]) / (sizes[right] - sizes[left])
    weighted = values * np.sqrt(widths)
    lengths = np.linalg.norm(weighted, axis=1, keepdims=True)
    return np.divide(weighted, lengths, out=np.zeros_like(weighted), where=lengths > 1e-10)


def distinct(dictionary, labels, y):
    """Nearest three distinct catalog labels by spectral angle."""
    dots = dictionary @ y
    result = []
    for j in np.argsort(-dots, kind="stable"):
        if not np.any(dictionary[j]) or labels[j] in result:
            continue
        result.append(labels[j])
        if len(result) == BUDGET:
            break
    return result


def nonnegative_fit(basis, y):
    """Exact small NNLS via enumeration of faces. At most three columns."""
    if not 1 <= basis.shape[1] <= BUDGET:
        raise ValueError("basis exceeds the shortlist budget")
    best = np.zeros(basis.shape[1])
    loss = y @ y
    for size in range(1, basis.shape[1] + 1):
        for kept in combinations(range(basis.shape[1]), size):
            matrix = basis[:, kept]
            weights = np.linalg.lstsq(matrix, y, rcond=None)[0]
            if np.any(weights <= 1e-10):
                continue
            residual = y - matrix @ weights
            error = residual @ residual
            if error < loss:
                loss = error
                best.fill(0)
                best[list(kept)] = weights
    return best


def pursuit(dictionary, labels, y):
    """Greedy nonnegative pursuit with a full refit after each selection."""
    picked = []
    residual = y
    for _ in range(BUDGET):
        dots = dictionary @ residual
        for j in picked:
            dots[labels == labels[j]] = -np.inf
        candidate = int(np.argmax(dots))
        if dots[candidate] <= 1e-10:
            break
        picked.append(candidate)
        basis = dictionary[picked].T
        weights = nonnegative_fit(basis, y)
        residual = y - basis @ weights
    if not picked:
        return []
    return [labels[picked[k]] for k in np.argsort(-weights, kind="stable") if weights[k] > 0]


def predict(x, ref_y, names, query, window):
    """No test ID, title, recipe or expected label count enters this function."""
    lo, hi = WINDOWS[window]
    requested = (x >= lo) & (x <= hi)
    chosen = requested & np.isfinite(query) & (query > 0)
    n = int(chosen.sum())
    if n < 3 or n < 0.98 * requested.sum() or np.diff(x[chosen]).max() > 30:
        return n, {name: [] for name in METHODS}
    values = np.vstack([ref_y[:, chosen], query[chosen]])
    result = {}
    for prefix, local in [("", False), ("local_", True)]:
        vectors = features(x[chosen], values, local)
        dictionary, target = vectors[:-1], vectors[-1]
        if not np.any(target):
            result[prefix + "angle"] = []
            result[prefix + "pursuit"] = []
        else:
            result[prefix + "angle"] = distinct(dictionary, names, target)
            result[prefix + "pursuit"] = pursuit(dictionary, names, target)
    return n, result


def evaluate(path, timings=None):
    rows = cases()
    axes, bank, queries = load(path, rows)
    cohorts = [
        ("ASDFR", "physical"),
        ("BECK", "physical"),
        ("BECK", "areal"),
        ("BECK", "natural"),
    ]
    for sensor, kind in cohorts:
        cohort = [r for r in rows if r["sensor"] == sensor and r["status"] == kind]
        settings = [("catalog", bank[sensor])]
        reduced = without_relatives(bank[sensor], cohort)
        if len(reduced) != len(bank[sensor]):
            settings.append(("excluded", reduced))
        for mode, refs in settings:
            names = np.array([r.mineral for r in refs])
            library = np.stack([r.y for r in refs])
            for window in WINDOWS:
                results = []
                for row in cohort:
                    query = queries[int(row["record"])]
                    start = perf_counter_ns()
                    n, ranked = predict(axes[sensor], library, names, query, window)
                    if timings is not None:
                        timings.append((perf_counter_ns() - start) / 1e6)
                    results.append((n, ranked))
                # Only after all rankings are frozen do we join component labels.
                for row, (n, ranked) in zip(cohort, results):
                    labels = row["labels"].split()
                    yield dict(
                        sensor=sensor,
                        kind=kind,
                        mode=mode,
                        window=window,
                        references=len(refs),
                        classes=len(set(names)),
                        id=row["id"],
                        record=row["record"],
                        channels=n,
                        labels=labels,
                        absent=sorted(set(labels) - set(names)),
                        **ranked,
                    )


def measure(rows, method):
    """All requested components count, including absent references and refusals."""
    truths = [set(r["labels"]) for r in rows]
    hits = [len(set(r[method]) & t) for r, t in zip(rows, truths)]
    return dict(
        hits=sum(hits),
        needed=sum(map(len, truths)),
        proposed=sum(len(r[method]) for r in rows),
        covered=sum(h == len(t) for h, t in zip(hits, truths)),
        answered=sum(bool(r[method]) for r in rows),
    )


def report(rows):
    print("sensor kind mode window refs/classes cases absent | " + " | ".join(METHODS))
    print("Each method shows hits/needed, suggestions, covered cases, answered cases.")
    for group, iterator in groupby(
        rows, key=lambda r: tuple(r[k] for k in ("sensor", "kind", "mode", "window"))
    ):
        block = list(iterator)
        first = block[0]
        size = f"{first['references']}/{first['classes']}"
        numbers = []
        for method in METHODS:
            totals = measure(block, method)
            numbers.append("{hits}/{needed} {proposed} {covered} {answered}".format(**totals))
        print(
            *group,
            size,
            len(block),
            sum(len(r["absent"]) for r in block),
            "|",
            " | ".join(numbers),
        )


def details(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: " ".join(v) if isinstance(v, list) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--details", action="store_true", help="print per-case CSV")
    output.add_argument("--time", action="store_true", help="time all four rankings")
    args = parser.parse_args()
    timings = []
    rows = list(evaluate(args.archive, timings))
    if args.details:
        details(rows)
    elif args.time:
        print("Per query, all methods, including features, excluding archive load")
        print(
            f"n={len(timings)} median={np.median(timings):.2f} ms p95={np.percentile(timings, 95):.2f} ms"
        )
    else:
        report(rows)
