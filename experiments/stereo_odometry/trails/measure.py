"""Location is read only after the causal camera streams have been sealed."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np

from rover_replay.records import canonical, parse, digest
from .. import audit
from . import record as r


@dataclass(frozen=True)
class Chain:
    xyz: np.ndarray
    segments: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        pose = np.eye(4)
        chain = [pose[:3, 3]]
        segment = [0]
        for row in rows[1:]:
            ok = row["accepted"]
            pose = pose @ np.asarray(row["transform"]) if ok else np.eye(4)
            chain.append(pose[:3, 3])
            segment.append(segment[-1] + int(not ok))
        return cls(np.array(chain), np.array(segment))

    def length(self, a, b):
        ok = self.segments[a] == self.segments[b]
        v = np.linalg.norm(self.xyz[b] - self.xyz[a], axis=1)
        return np.where(ok, v, np.nan)


def lengths(gps, chains, distance):
    """Use the first recorded endpoint crossing a reference travel threshold."""
    cumulative = np.r_[0.0, np.linalg.norm(np.diff(gps, axis=0), axis=1).cumsum()]
    end = np.searchsorted(cumulative, cumulative + distance)
    start = np.flatnonzero(end < len(gps))
    end = end[start]
    truth = np.linalg.norm(gps[end] - gps[start], axis=1)
    methods = {name: x.length(start, end) for name, x in chains.items()}
    return truth, methods


def ratio(gps, track):
    measured, out = lengths(gps, {"camera": track}, 10.0)
    estimated = out["camera"]
    ok = np.isfinite(estimated) & (estimated > 0.0)
    if not ok.any():
        raise ValueError("no supported calibration windows")
    return float(np.median(measured[ok] / estimated[ok]))


def metrics(rows, initial, gps, factor):
    # Reuse the checked pose convention and connected-prefix scoring routine.
    if not np.isfinite(factor) or not 0.8 <= factor <= 1.2:
        raise ValueError("unexpected diagnostic scale")
    records = []
    for row in rows[1:]:
        step = dict(accepted=row["accepted"], reason=row["reason"], solve_ns=0)
        if row["accepted"]:
            t = np.array(row["transform"], dtype=np.float64, copy=True)
            t[:3, 3] *= factor
            step["transform"] = t
        records.append(dict(matching_ns=0, methods={"camera": step}))
    result = audit.score(records, initial, gps, "camera")
    end = result.pop("estimated_enu_prefix")[-1]
    residual = np.array(end) - gps[result["prefix_pairs"] - 1]
    result["prefix_end_horizontal_m"] = float(np.linalg.norm(residual[:2]))
    del result["compute_ms"]
    return result


def overview(rows):
    kept = [x for x in rows if x["accepted"]]
    fields = ("tracks", "supported", "landmarks", "long", "iterations")
    chain = (
        np.diff(
            [
                -1,
                *[i for i, x in enumerate(rows[1:]) if not x["accepted"]],
                len(rows) - 1,
            ]
        )
        - 1
    )
    return dict(
        attempts=sum(x["recovery"] for x in rows),
        substituted=sum(x["replaced"] for x in rows),
        longest_chain=int(chain.max()),
        losses=[
            dict(frame=x["frame"], stamp_us=x["stamp_us"], reason=x["reason"])
            for x in rows[1:]
            if not x["accepted"]
        ],
        pair_fallback=dict(Counter(x["refinement"] for x in kept if x["refinement"])),
        tracks={k: audit.stats([x[k] for x in kept]) for k in fields},
    )


def paired(gps, chains, gains):
    out = {}
    for distance in (1, 5, 10, 25):
        actual, estimate = lengths(gps, chains, distance)
        supported = np.logical_and.reduce([np.isfinite(v) for v in estimate.values()])
        loss = {
            k: np.abs(gains[k] * v[supported] - actual[supported])
            for k, v in estimate.items()
        }
        delta = loss["reduced"] - loss["reference"]
        out[str(distance)] = dict(
            possible=len(actual),
            compared=int(supported.sum()),
            errors={k: audit.stats(v) for k, v in loss.items()},
            changed_m=audit.stats(delta),
            better=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
        )
    return out


def gates(before, after, raw, comparison):
    """Only unscaled measurements enter this function."""
    reference, reduced = raw["reference"], raw["reduced"]
    if not all(comparison[d]["compared"] for d in ("10", "25")):
        raise ValueError("too few connected windows")
    ten = comparison["10"]["errors"]
    change = [ten["reduced"][f] - ten["reference"][f] for f in ("median", "p95")]
    long = comparison["25"]["errors"]
    endpoint = True
    if reference["continuous"]:
        limit = reference["end_horizontal_m"]
        endpoint = bool(
            reduced["continuous"]
            and reduced["end_horizontal_m"] <= limit + max(0.25, 0.05 * limit)
        )
    a, b = before[1:], after[1:]
    if len(a) != len(b):
        raise ValueError("mismatched route")
    return dict(
        coverage=all(
            not x["accepted"] or y["accepted"] for x, y in zip(a, b, strict=True)
        ),
        same_gaps=all(
            (x["reason"] == "capture_gap") == (y["reason"] == "capture_gap")
            for x, y in zip(a, b, strict=True)
        ),
        ten_m_tolerance=max(change) <= 0.002,
        ten_m_improved=min(change) < 0,
        long_tail=long["reduced"]["p95"] - long["reference"]["p95"] <= 0.010,
        horizontal_terminal=endpoint,
    )


def aligned(root, folder, number):
    route = r.route(number)
    records, inputs = {}, {}
    for method in r.METHODS:
        records[method], inputs[method] = r.load(folder, route, method)
    stamps = route.times(root)
    gaps = np.diff(stamps) > r.capture.GAP
    for rows in records.values():
        if [x["stamp_us"] for x in rows] != stamps or not np.array_equal(
            [x["reason"] == "capture_gap" for x in rows[1:]], gaps
        ):
            raise ValueError("clock alignment")
    initial, gps = route.reference(root)
    return records, inputs, initial, gps


def fit(root, folder, output, verify=False):
    """Median of three within-section median ratios, using development only."""
    section, inputs = {}, {}
    for number in r.DEVELOPMENT:
        records, ids, _, gps = aligned(root, folder, number)
        section[str(number)] = {
            k: ratio(gps, Chain.from_rows(x)) for k, x in records.items()
        }
        inputs[str(number)] = ids
    factors = {
        k: float(np.median([row[k] for row in section.values()])) for k in r.METHODS
    }
    data = dict(
        format="stereo-trails-scale-1", sections=section, inputs=inputs, factors=factors
    )
    return r.write(output, canonical(data), verify)


def load_scale(path, expected):
    raw = path.read_bytes()
    obj = parse(raw)
    if (
        digest(raw) != expected
        or canonical(obj) != raw
        or obj["format"] != "stereo-trails-scale-1"
        or set(obj["sections"]) != set(map(str, r.DEVELOPMENT))
        or set(obj["inputs"]) != set(obj["sections"])
        or set(obj["factors"]) != set(r.METHODS)
    ):
        raise ValueError("unknown scale calibration")
    for k, v in obj["factors"].items():
        if v != float(np.median([x[k] for x in obj["sections"].values()])):
            raise ValueError("wrong development aggregate")
    return obj


def assess(root, folder, number, calibration, key, output, verify=False):
    lock = load_scale(calibration, key)
    records, inputs, initial, gps = aligned(root, folder, number)
    if number in r.DEVELOPMENT and lock["inputs"][str(number)] != inputs:
        raise ValueError("development identity changed")
    chains = {k: Chain.from_rows(x) for k, x in records.items()}
    report = dict(
        format="stereo-trails-metrics-1",
        route=number,
        inputs=inputs,
        calibration=key,
        distance_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
        summary={m: overview(rows) for m, rows in records.items()},
    )
    for mode, gains in (
        ("raw", {m: 1.0 for m in r.METHODS}),
        ("scaled", lock["factors"]),
    ):
        paths = {
            m: metrics(rows, initial, gps, gains[m]) for m, rows in records.items()
        }
        common = paired(gps, chains, gains)
        report[mode] = dict(pose=paths, windows=common)
        if mode == "raw":
            report["criteria"] = gates(
                records["reference"], records["reduced"], paths, common
            )
    return r.write(output / f"{number:02d}-report.json", canonical(report), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--digest")
    p.add_argument("--numbers", type=int, nargs="+", choices=r.ALL)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not any((args.score, args.digest, args.numbers)):
        print(fit(args.root, args.folder, args.calibration, args.verify))
        return
    if not all((args.score, args.digest, args.numbers)):
        p.error("use --numbers with --score and --digest")
    for n in args.numbers:
        key = assess(
            args.root,
            args.folder,
            n,
            args.calibration,
            args.digest,
            args.score,
            args.verify,
        )
        print(n, key)


if __name__ == "__main__":
    main()
