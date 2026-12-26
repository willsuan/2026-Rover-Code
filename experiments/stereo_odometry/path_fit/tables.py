"""Export aggregate route measurements without images or individual motions."""

from __future__ import annotations

import argparse
from pathlib import Path
import csv
import io

from rover_replay.records import parse
from ..trails import timing, record
from ..centres import study as previous
from . import model, study


def rounded(value):
    return round(value, 6)


def rows(report):
    for section, view, _ in previous.cases(report["split"]):
        data = report["results"][str(section)][view]
        for name in model.WIDTH:
            candidate = "scalar" if name == "factory" else name
            source = "stock" if name == "factory" else "test"
            r = data["comparisons"][candidate]["factory"]
            step = r["steps"][source]
            end = r["prefix"][source]
            ten = r["windows"]["10"][source]
            angle = r["bearing"]["absolute_deg"][source]
            bends = r["bend"]["absolute_deg"][source]
            yield dict(
                split=report["split"],
                section=section,
                view=view,
                family=name,
                intervals=r["intervals"],
                accepted=step["accepted"],
                step_over200mm=step["over_200mm"],
                step_over1m=step["over_1m"],
                prefix=r["prefix"]["intervals"],
                travel_m=rounded(r["prefix"]["travel_m"]),
                rms_xy_m=rounded(end["rms_horizontal_m"]),
                end_xy_m=rounded(end["end_horizontal_m"]),
                end_xyz_m=rounded(end["end_spatial_m"]),
                directions=r["bearing"]["paired"],
                bearing95_deg=rounded(angle["p95"]) if angle else "",
                bend95_deg=rounded(bends["p95"]) if bends else "",
                possible10=r["windows"]["10"]["possible"],
                supported10=ten["connected"],
                success10=ten["success"],
                median10_mm=rounded(ten["supported_m"]["median"] * 1000),
                bias10_mm=rounded(ten["signed_median_m"] * 1000),
                p95_10_mm=rounded(ten["supported_m"]["p95"] * 1000),
                p95_25_mm=rounded(
                    r["windows"]["25"][source]["supported_m"]["p95"] * 1000
                ),
                **{
                    f"angle95_{m}_deg": rounded(data["angle_deg"][str(m)][name]["p95"])
                    if str(m) in data["angle_deg"]
                    else ""
                    for m in (10, 25, 50, 100)
                },
            )


def export(root, prior, folder, out, expected, *, verify=False):
    timing.preflight()
    stream = io.StringIO(newline="")
    writer = None
    for split in ("dev", "eval"):
        lock, outputs, key = study.gather(
            root, prior, folder, split, expected, verify=True
        )
        study.score(root, folder, split, lock, outputs, key, verify=True)
        report = parse((folder / f"{split}-metrics.json").read_bytes())
        for row in rows(report):
            if writer is None:
                writer = csv.DictWriter(
                    stream, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
    return record.write(out, stream.getvalue().encode(), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", required=True, dest="expected")
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
