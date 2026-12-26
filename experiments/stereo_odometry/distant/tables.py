"""Aggregate diagnostic and task metrics, omitting imagery, tracks and poses."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

from rover_replay.records import parse
from ..centres import study as earlier
from ..trails import timing, record
from . import angles, study


def rows(split, report, forecasts, primary):
    for n, v, _ in earlier.cases(split):
        updates = forecasts["cases"][f"{n:02d}-{v}"]["updates"]
        data = report["results"][str(n)][v]
        names = (*angles.TRIALS,) if split == "dev" else (primary,)
        for name in ("stock", *names):
            candidate = primary if name == "stock" else name
            where = "stock" if name == "stock" else "test"
            details = updates.get(name, {})
            causes = details.get("causes", {})
            changes = details.get("correction_deg")
            for scale, r in data["metrics"][candidate].items():
                prefix = r["prefix"]
                end = prefix[where]
                steps = r["steps"][where]
                ten = r["windows"]["10"][where]
                bearing = r["bearing"]["absolute_deg"][where]
                rounds = details.get("opportunities", 0)
                active = details.get("active", 0)
                yield dict(
                    split=split,
                    section=n,
                    view=v,
                    model=name,
                    scale=scale,
                    intervals=r["intervals"],
                    accepted=steps["accepted"],
                    opportunities=rounds,
                    applied=active,
                    refused=rounds - active,
                    weak=causes.get("weak", 0),
                    inconsistent=causes.get("inconsistent", 0),
                    weak_information=causes.get("weak_information", 0),
                    departure=causes.get("departure", 0),
                    singular=causes.get("singular", 0),
                    limited=causes.get("limited", 0),
                    update95_deg=changes["p95"] if changes else None,
                    shape_loss=data["scores"][name],
                    **{
                        f"angle95_{h}_deg": data["angles_deg"][name][str(h)]["p95"]
                        for h in (10, 25, 50, 100)
                    },
                    prefix=prefix["intervals"],
                    travel_m=prefix["travel_m"],
                    complete=prefix["complete"],
                    rms_xy_m=end["rms_horizontal_m"] if prefix["intervals"] else None,
                    end_xy_m=end["end_horizontal_m"] if prefix["intervals"] else None,
                    rms_xyz_m=end["rms_spatial_m"] if prefix["intervals"] else None,
                    end_xyz_m=end["end_spatial_m"] if prefix["intervals"] else None,
                    bearing_windows=r["bearing"]["paired"],
                    bearing95_deg=bearing["p95"] if bearing else None,
                    step_over1m=steps["over_1m"],
                    possible10=r["windows"]["10"]["possible"],
                    supported10=ten["connected"],
                    success10=ten["success"],
                    median10_mm=1000 * ten["supported_m"]["median"],
                    p95_10_mm=1000 * ten["supported_m"]["p95"],
                    p95_25_mm=1000 * r["windows"]["25"][where]["supported_m"]["p95"],
                )


def export(root, prior, folder, out, selection, *, verify=False):
    timing.preflight()
    fixed = study.frozen(folder, selection)
    target = io.StringIO(newline="")
    writer = None
    for split in ("dev", "eval"):
        lock, histories, key = study.gather(
            root,
            prior,
            folder,
            split,
            selection if split == "eval" else None,
            verify=True,
        )
        study.score(root, folder, split, lock, histories, key, verify=True)
        report = parse((folder / f"{split}-report.json").read_bytes())
        forecasts = parse((folder / f"{split}-forecasts.json").read_bytes())
        for row in rows(split, report, forecasts, fixed["selection"]["primary"]):
            if writer is None:
                writer = csv.DictWriter(
                    target, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(
                {k: round(x, 6) if type(x) is float else x for k, x in row.items()}
            )
    return record.write(out, target.getvalue().encode(), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--selection", required=True)
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
