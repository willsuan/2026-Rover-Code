"""Export aggregates and coarse travel bins without camera samples or positions."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from rover_replay.records import parse
from ..centres import study as grid
from ..distant import profile
from ..trails import record, timing
from . import capture, stream, study


def rows(report, receipts, joint):
    split = report["split"]
    models = stream.METHODS if split == "dev" else (report["decision"]["primary"],)
    for n, v, _ in grid.cases(split):
        row = report["results"][str(n)][v]
        methods = receipts["receipts"][f"{n:02d}-{v}.json"]["updates"]
        for method in ("stock", "joint", *models):
            controls = method in ("stock", "joint")
            name = "stock" if controls else method
            source = "stock" if method == "joint" else "test"
            info = (
                joint["cases"][f"{n:02d}-{v}"]["updates"]["joint"]
                if method == "joint"
                else methods.get(method, {})
            )
            for scale, value in row["comparisons"][name].items():
                prefix = value["prefix"]
                visible = prefix["intervals"] > 0
                endpoint = prefix[source]
                bearing = value["bearing"]["absolute_deg"][source]
                small = value["windows"]["10"][source]
                opportunities = info.get("opportunities", 0)
                applied = info.get("active", 0)
                yield dict(
                    split=split,
                    section=n,
                    view=v,
                    method=method,
                    scale=scale,
                    intervals=value["intervals"],
                    accepted=value["steps"][source]["accepted"],
                    prefix=prefix["intervals"],
                    travel_m=prefix["travel_m"],
                    rms_xy_m=endpoint["rms_horizontal_m"] if visible else None,
                    end_xy_m=endpoint["end_horizontal_m"] if visible else None,
                    end_xyz_m=endpoint["end_spatial_m"] if visible else None,
                    bearing_windows=value["bearing"]["paired"],
                    bearing95_deg=bearing["p95"] if bearing else None,
                    step_over1m=value["steps"][source]["over_1m"],
                    shape=row["loss"][method],
                    angle95_100_deg=row["angles"][method]["100"]["p95"],
                    possible10=value["windows"]["10"]["possible"],
                    supported10=small["connected"],
                    success10=small["success"],
                    median10_mm=small["supported_m"]["median"] * 1000.0,
                    p95_10_mm=small["supported_m"]["p95"] * 1000.0,
                    p95_25_mm=value["windows"]["25"][source]["supported_m"]["p95"]
                    * 1000.0,
                    opportunities=opportunities,
                    applied=applied,
                    refused=opportunities - applied,
                    weak=info.get("causes", {}).get("weak", 0),
                    limited=info.get("causes", {}).get("limited", 0),
                    bridges=info.get("bridges", 0),
                    extra_attempts=info.get("extra_attempts", 0),
                    **{
                        field: info.get(field)
                        for field in ("seeds", "temporal", "consistent", "retained")
                    },
                )


def grouped(root, observations, selected):
    for (n, v), (variants, events) in observations.items():
        initial, gps = record.route(n).reference(root)
        labels, edges = profile.bins(gps)
        errors = {
            name: profile.errors(data, initial, gps) for name, data in variants.items()
        }
        intervals = list(capture.observations.intervals(variants["stock"]))
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            where = labels == i
            if int(where.sum()) < 20:
                raise ValueError("insufficient observations")
            updates = [
                (start, event["methods"][selected])
                for (start, end, _), event in zip(intervals, events, strict=True)
                if labels[end] == i
            ]
            active = [(start, x) for start, x in updates if x["omega"] is not None]
            retained = [x["attempts"][-1]["retained"] for _, x in updates]
            yield dict(
                section=n,
                view=v,
                method=selected,
                start_travel_m=float(a),
                end_travel_m=float(b),
                observations=int(where.sum()),
                opportunities=len(updates),
                applied=len(active),
                bridges=sum(x["attempts"][-1]["start"] < start for start, x in active),
                median_tracks=float(np.median(retained)) if retained else None,
                **{
                    f"{k}_rms_xy_m": float(np.sqrt(np.mean(errors[k][where] ** 2)))
                    for k in ("stock", "joint", selected)
                },
            )


def write(path, values, verify):
    contents = io.StringIO(newline="")
    writer = None
    for row in values:
        if writer is None:
            writer = csv.DictWriter(contents, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(
            {k: round(v, 6) if type(v) is float else v for k, v in row.items()}
        )
    if writer is None:
        raise ValueError("empty report")
    return record.write(path, contents.getvalue().encode(), verify)


def export(root, prior, bearings, folder, out, choice, selection, *, verify=False):
    timing.preflight()
    table = []
    name = study.frozen(folder, selection)["primary"]
    for split in ("dev", "eval"):
        study.score(
            root,
            prior,
            bearings,
            folder,
            split,
            choice=choice,
            selection=selection if split == "eval" else None,
            verify=True,
        )
        report = parse((folder / f"{split}-report.json").read_bytes())
        receipts = parse((folder / f"{split}.json").read_bytes())
        joint = parse((bearings / f"{split}-forecasts.json").read_bytes())
        table.extend(rows(report, receipts, joint))
    events, _ = capture.gather(
        root, prior, bearings, folder, "eval", choice=choice, selection=selection
    )
    print(write(out / "comparisons.csv", table, verify))
    print(write(out / "profile.csv", grouped(root, events, name), verify))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "bearings", "folder", "out"):
        p.add_argument(name, type=Path)
    for name in ("choice", "selection"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--verify", action="store_true")
    export(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
