"""Byte-check the rounded, aggregate panel against the full synthetic score."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from keyframe_motion import cohort
from rover_replay.records import digest, parse

from . import replay, scenes, score

COLUMNS = (
    "group",
    "condition",
    "reader",
    "motions",
    "mean_endpoint_mm",
    "p95_endpoint_mm",
    "worst_endpoint_mm",
    "end_over_80_mm",
    "end_over_200_mm",
    "mean_path_mm",
    "mean_between_exposures_mm",
    "worst_step_mm",
)


def verified(root):
    comparison = score.run(root, verify=True)
    result = (root / "results.json").read_bytes()
    calibration = (root / "calibration.json").read_bytes()
    report = parse(result)
    if digest(result) != comparison or digest(calibration) != report["calibration"]:
        raise ValueError("changed exposure evidence")
    return report, parse(calibration), comparison


def panel(report):
    if report["format"] != "exposure-comparison-1" or report["scope"] != "synthetic":
        raise ValueError("wrong comparison schema")
    text = StringIO()
    out = csv.writer(text, lineterminator="\n")
    out.writerow(COLUMNS)
    for group in scenes.GROUPS:
        for name in scenes.VIEWS:
            section = report["groups"][group][name]
            if (
                section["motions"] != len(scenes.TEST) * scenes.TAKE
                or section["views"] != 1
                or set(section["scores"]) != set(replay.METHODS)
            ):
                raise ValueError("incomplete score panel")
            for method in replay.METHODS:
                values = section["scores"][method]
                out.writerow(
                    (
                        group,
                        name,
                        method,
                        section["motions"],
                        *(
                            f"{1000 * values[key]:.2f}"
                            for key in ("mean_m", "p95_m", "worst_m")
                        ),
                        values["over80"],
                        values["over200"],
                        *(
                            f"{1000 * values[key]:.2f}"
                            for key in ("path_m", "between_m", "worst_step_m")
                        ),
                    )
                )
    return text.getvalue().encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(cohort.save(a.out, panel(verified(a.root)[0]), a.verify))


if __name__ == "__main__":
    main()
