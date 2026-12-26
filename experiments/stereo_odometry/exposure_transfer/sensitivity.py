"""Check distance independently and test threshold, sampling and heading effects."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path
import sys

import numpy as np

from rover_replay.records import digest, parse, seal

from ..trails import drift, measure, record
from . import capture, faults, reader, score

THRESHOLDS_MM = (50, 80, 100, 125, 150, 200)
OFFSETS_M = (0, 2, 4, 6, 8)
CAP_M = 0.25


def windows(gps):
    """Walk forward through the survey with a monotone right pointer."""
    travel = np.r_[0.0, np.linalg.norm(np.diff(gps, axis=0), axis=1).cumsum()]
    stop = 0
    end = []
    for start in travel:
        target = start + 10.0
        while stop < len(travel) and travel[stop] < target:
            stop += 1
        if stop == len(travel):
            break
        end.append(stop)
    if not end:
        raise ValueError("no independent windows")
    end = np.asarray(end, int)
    actual = np.linalg.norm(gps[end] - gps[: len(end)], axis=1)
    return travel, end, actual


def non_overlapping(travel, end, offset):
    index = int(np.searchsorted(travel, offset))
    keep = []
    while index < len(end):
        keep.append(index)
        if end[index] <= index:
            raise ValueError("invalid advancing window")
        index = int(end[index])
    return np.asarray(keep, int)


def compose(rows, end, actual):
    """Independent product per window, never subtract two integrated positions."""
    n = len(end)
    start = np.arange(n)
    lengths = end - start
    if (
        start.shape != actual.shape
        or lengths.size == 0
        or lengths.min() < 1
        or end.max() >= len(rows)
    ):
        raise ValueError("wrong interval bounds")
    mask = np.asarray([r["accepted"] for r in rows], bool)
    # Rejected intervals carry a dummy matrix only for the vectorized
    # product. No result depending on one can enter a comparison.
    transforms = np.repeat(np.eye(4)[None], len(rows), axis=0)
    if mask.any():
        transforms[mask] = np.asarray([r["transform"] for r in rows if r["accepted"]])
    if not np.isfinite(transforms).all():
        raise ValueError("invalid stored transform")
    composed = np.repeat(np.eye(4)[None], n, axis=0)
    good = np.ones(n, bool)
    for step in range(1, int(lengths.max()) + 1):
        active = np.flatnonzero(lengths >= step)
        good[active] &= mask[active + step]
        use = active[good[active]]
        composed[use] = composed[use] @ transforms[use + step]
    length = np.linalg.norm(composed[:, :3, 3], axis=1)
    return np.where(good, length - actual, np.nan), composed[:, :3, 3]


def difference(rows, end, actual):
    return compose(rows, end, actual)[0]


def validate(signed, expected, *, retain_failure=False):
    absolute = np.abs(signed)
    valid = np.isfinite(absolute)
    if expected["supported"] != int(valid.sum()) or expected["success"] != int(
        (absolute <= 0.1).sum()
    ):
        raise ValueError("different chord counts")
    old = expected["supported_m"]
    fields = ("median", "p95", "max")
    if valid.any():
        if old is None:
            raise ValueError("missing chord statistics")
        stats = np.quantile(absolute[valid], [0.5, 0.95, 1.0])
        gaps = np.abs(stats - [old[k] for k in fields])
        passed = bool((gaps <= 1e-9).all())
        if not passed and not retain_failure:
            raise ValueError("different chord percentiles")
        return dict(
            stats_within_1nm=int(passed),
            **{
                f"{k}_gap_nm": round(float(gap) * 1e9, 7)
                for k, gap in zip(fields, gaps, strict=True)
            },
        )
    elif old is not None:
        raise ValueError("unexpected unsupported chord statistics")
    return dict(stats_within_1nm="", **{f"{k}_gap_nm": "" for k in fields})


def rotation_diagnostic(records, end, signed, vectors):
    """Post-hoc check only. Never alter a length, orientation or success count."""
    direct = np.flatnonzero(np.isfinite(signed))
    chain = measure.Chain.from_rows(records)
    global_length = chain.length(np.arange(len(end)), end)
    if not np.array_equal(np.isfinite(global_length), np.isfinite(signed)):
        raise ValueError("different support masks")
    if not len(direct):
        return dict(
            max_global_gap_nm="", max_with_start_rotation_nm="", rotation_defect=""
        )
    rotations = np.repeat(np.eye(3)[None], len(records), axis=0)
    for i in range(1, len(records)):
        step = records[i]
        if step["accepted"]:
            rotations[i] = rotations[i - 1] @ np.asarray(step["transform"])[:3, :3]
    basis = rotations[direct]
    local = vectors[direct]
    rotated = (basis @ local[:, :, None])[:, :, 0]
    defect = np.linalg.norm(basis.transpose(0, 2, 1) @ basis - np.eye(3), axis=(1, 2))

    def gap(v):
        return round(
            float(np.max(np.abs(np.linalg.norm(v, axis=1) - global_length[direct])))
            * 1e9,
            7,
        )

    return dict(
        max_global_gap_nm=gap(local),
        max_with_start_rotation_nm=gap(rotated),
        rotation_defect=f"{defect.max():.7e}",
    )


def statistics(signed, samples):
    absolute = np.abs(signed)
    ok = np.isfinite(signed)
    loss = np.where(ok, np.minimum(absolute, CAP_M), CAP_M)
    values = dict(
        possible=len(signed),
        supported=int(ok.sum()),
        signed_median_mm=round(float(np.median(signed[ok]) * 1000), 3)
        if ok.any()
        else "",
        capped_mean_mm=round(float(loss.mean() * 1000), 3),
    )
    for limit in THRESHOLDS_MM:
        values[f"within_{limit}_mm"] = int((absolute <= limit / 1000).sum())
    for offset, ids in samples.items():
        values[f"offset_{offset}m_possible"] = len(ids)
        values[f"offset_{offset}m_within_100_mm"] = int((absolute[ids] <= 0.1).sum())
    return values


def angles(chains, travel, gps, initial):
    yaw = drift.direction(travel, gps, chains, initial, 10)
    bend = drift.bends(travel, gps, chains, 10)
    out = {}
    for key in chains:
        values = {}
        for name, panel in (("bearing", yaw), ("bend", bend)):
            stat = panel["absolute_deg"][key]
            values[name + "_paired"] = panel["paired"]
            for field in ("median", "p95", "max"):
                values[f"{name}_{field}_degrees"] = (
                    round(stat[field], 5) if stat else ""
                )
        out[key] = values
    return out


def coverage(raw, adaptive):
    """After scoring, split successes into shared and newly supported windows."""
    a, b = np.isfinite(raw), np.isfinite(adaptive)
    previously, now = np.abs(raw) <= 0.1, np.abs(adaptive) <= 0.1
    both = a & b
    return dict(
        common=int(both.sum()),
        raw_common_good=int((both & previously).sum()),
        adaptive_common_good=int((both & now).sum()),
        gained_common=int((both & now & ~previously).sum()),
        lost_common=int((both & previously & ~now).sum()),
        restored=int((b & ~a).sum()),
        restored_good=int((now & ~a).sum()),
        lost_good_to_gap=int((previously & ~b).sum()),
    )


def rows(
    section,
    initial,
    gps,
    streams,
    primary,
    *,
    retain_failure=False,
    show_coverage=False,
):
    travel, end, actual = windows(gps)
    samples = {k: non_overlapping(travel, end, k) for k in OFFSETS_M}
    for view in faults.VIEWS:
        data = {m: streams[section, view, m]["observations"] for m in reader.METHODS}
        chains = {m: measure.Chain.from_rows(data[m]) for m in ("raw", "adaptive")}
        orientation = angles(chains, travel, gps, initial)
        empty = {k: "" for k in orientation["raw"]}
        window = primary[view]["windows"]["10"]
        if window["possible"] != len(end):
            raise ValueError("different number of possible windows")
        paired = {}
        for mode, observations in data.items():
            signed, vectors = compose(observations, end, actual)
            comparison = validate(
                signed, window["readers"][mode], retain_failure=retain_failure
            )
            if comparison["stats_within_1nm"] == 0:
                print(
                    f"FAILED 1 nm statistic check on {section} {view} {mode}",
                    file=sys.stderr,
                )
            if mode in chains:
                paired[mode] = signed
            yield dict(
                section=section,
                condition=view,
                reader=mode,
                **statistics(signed, samples),
                **orientation.get(mode, empty),
                **comparison,
                **rotation_diagnostic(observations, end, signed, vectors),
            )
        if show_coverage:
            print(section, view, coverage(**paired), file=sys.stderr)


def run(
    root,
    references,
    folder,
    out,
    *,
    verify=False,
    retain_failure=False,
    show_coverage=False,
):
    key = score.run(root, references, folder, "eval", verify=True)
    main = (folder / "eval-summary.json").read_bytes()
    if digest(main) != key:
        raise ValueError("changed transfer summary")
    report = parse(main)
    streams, source = capture.inspect_split(root, references, folder, "eval")
    if source != report["sources"]["eval"]:
        raise ValueError("changed sealed observations")
    records = []
    for section in faults.EVALUATE:
        initial, gps = record.route(section).reference(root)
        records.extend(
            rows(
                section,
                initial,
                gps,
                streams,
                report["sections"][str(section)]["views"],
                retain_failure=retain_failure,
                show_coverage=show_coverage,
            )
        )
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    blob = text.getvalue().encode("ascii")
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("changed sensitivity diagnostic")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "references", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--show-coverage",
        action="store_true",
        help="Split the success change into continuity and accuracy on shared windows",
    )
    p.add_argument(
        "--retain-failure",
        action="store_true",
        help="Keep a failed 1 nm statistic check in the output. Counts must still match exactly.",
    )
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
