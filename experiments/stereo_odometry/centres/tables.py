"""Export only aggregate geometry measurements after replaying both scoring passes."""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import io

from rover_replay.records import parse
from ..trails import record, timing
from . import study


def value(stats, key, scale=1.0):
    return round(stats[key] * scale, 6) if stats else ""


def summarize(result, method, label):
    step = result["steps"][method]
    prefix = result["prefix"][method]
    w = result["windows"]
    t, q = w["10"][method], w["25"][method]
    return {
        f"{label}_{k}": v
        for k, v in dict(
            accepted=step["accepted"],
            over200mm=step["over_200mm"],
            over1m=step["over_1m"],
            rms_xy_m=value(prefix, "rms_horizontal_m"),
            end_xy_m=value(prefix, "end_horizontal_m"),
            end_xyz_m=value(prefix, "end_spatial_m"),
            bearing95_deg=value(result["bearing"]["absolute_deg"][method], "p95"),
            bend95_deg=value(result["bend"]["absolute_deg"][method], "p95"),
            connected10=t["connected"],
            success10=t["success"],
            median10_mm=value(t["supported_m"], "median", 1000),
            p95_10_mm=value(t["supported_m"], "p95", 1000),
            median_bias10_mm=value(t, "signed_median_m", 1000)
            if t["connected"]
            else "",
            p95_25_mm=value(q["supported_m"], "p95", 1000),
            paired_median10_mm=value(t["paired_m"], "median", 1000),
            paired_p95_10_mm=value(t["paired_m"], "p95", 1000),
            paired_p95_25_mm=value(q["paired_m"], "p95", 1000),
        ).items()
    }


def rows(report):
    for n, view, names in study.cases(report["split"]):
        data = report["results"][str(n)][view]
        for name in names:
            if name == "stock":
                continue
            obs = data["detector"][name]
            for mode in ("factory", "scaled"):
                result = data["comparisons"][name][mode]
                if result is None:
                    continue
                w = result["windows"]
                yield dict(
                    split=report["split"],
                    section=n,
                    view=view,
                    candidate=name,
                    scale=mode,
                    intervals=result["intervals"],
                    prefix_intervals=result["prefix"]["intervals"],
                    prefix_m=value(result["prefix"], "travel_m"),
                    attempts=obs["attempts"],
                    swaps=obs["substituted"],
                    lost=result["steps"]["test"]["lost"],
                    new_over1m=result["steps"]["test"]["new_over_1m"],
                    possible10=w["10"]["possible"],
                    paired10=w["10"]["paired"],
                    possible25=w["25"]["possible"],
                    paired25=w["25"]["paired"],
                    bearings=result["bearing"]["paired"],
                    bends=result["bend"]["paired"],
                    **summarize(result, "stock", "stock"),
                    **summarize(result, "test", "test"),
                )


def export(root, prior, folder, out, development, *, verify=False):
    timing.preflight()
    blob = io.StringIO(newline="")
    writer = None
    for split, lock in (("dev", None), ("eval", development)):
        streams, source = study.gather(root, prior, folder, split, development=lock)
        study.score(root, folder, split, streams, source, lock, verify=True)
        report = parse((folder / f"{split}-report.json").read_bytes())
        for row in rows(report):
            if writer is None:
                writer = csv.DictWriter(blob, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    return record.write(out, blob.getvalue().encode(), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--development", required=True)
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
