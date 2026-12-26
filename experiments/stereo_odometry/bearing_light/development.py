"""Write or check only the completed development comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import parse
from ..trails import timing
from . import study, tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "bearings", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--choice", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    timing.preflight()
    study.score(
        args.root,
        args.prior,
        args.bearings,
        args.folder,
        "dev",
        choice=args.choice,
        verify=True,
    )
    report = parse((args.folder / "dev-report.json").read_bytes())
    receipts = parse((args.folder / "dev.json").read_bytes())
    joint = parse((args.bearings / "dev-forecasts.json").read_bytes())
    print(tables.write(args.out, tables.rows(report, receipts, joint), args.verify))


if __name__ == "__main__":
    main()
