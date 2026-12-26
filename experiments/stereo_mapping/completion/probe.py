"""Inspect failures of an existing camera replay without opening its images."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from rover_replay.records import digest, parse
from stereo_odometry.window.source import resolve
from . import CHECKS, METHODS, PRIMARY, compare


def inspect(rows, opponent="carry", count=3, index=None):
    accepted = [row for row in rows if row["status"] == "ok"]

    def gain(row):
        return row["all"][opponent] - row["all"]["adaptive"]

    losses = sorted([r for r in accepted if gain(r) < 0], key=gain)
    if index is not None:
        selected = [r for r in rows if r["index"] == index]
        if not selected:
            raise ValueError("frame is outside the comparison blocks")
    else:
        selected = losses[:count]
    records = []
    for row in selected:
        output = dict(index=row["index"], block=row["block"], status=row["status"])
        if row["status"] == "lost":
            output.update(reason=row["reason"], carry=row["all"]["carry"])
        elif row["status"] == "ok":
            output.update(
                inliers=row["inliers"],
                support=row["coverage"],
                improvement=gain(row),
                **{
                    name: {
                        method: row[name][method] for method in (opponent, "adaptive")
                    }
                    for name in ("all", "missing", "hole", "border")
                    if name in row
                },
            )
        records.append(output)
    return dict(
        opponent=opponent,
        accepted=len(accepted),
        refused=sum(r["status"] == "lost" for r in rows),
        adaptive_wins=sum(gain(r) > 0 for r in accepted),
        adaptive_losses=len(losses),
        opponent_missing_mae_on_losses=(
            compare.average([r["missing"][opponent] for r in losses])
            if losses
            else None
        ),
        examples=records,
    )


def read(study, section):
    folder = study / "completion"
    report = parse((folder / f"section{section}.json").read_bytes())
    route = resolve(section)
    schedule = [
        (index, block)
        for block, (a, b) in enumerate(compare.windows(route))
        for index in range(a, b + 1)
    ]
    if (
        report["model"] != digest((folder / "completion.json").read_bytes())
        or report["parent"] != digest((study / "model.json").read_bytes())
        or report["archive"] != route.archive
        or report["section"] != section
        or report["code"]["compare.py"] != digest(Path(compare.__file__).read_bytes())
        or [(r["index"], r["block"]) for r in report["rows"]] != schedule
        or report["summary"] != compare.summarize(report["rows"])
    ):
        raise ValueError("inconsistent appearance comparison")
    return report["rows"]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--section", type=int, choices=(PRIMARY, *CHECKS), default=PRIMARY
    )
    parser.add_argument("--opponent", choices=METHODS[:-1], default="carry")
    parser.add_argument("--count", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--index", type=int, help="one original camera index")
    args = parser.parse_args()
    rows = read(args.study, args.section)
    report = inspect(rows, args.opponent, args.count, args.index)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
