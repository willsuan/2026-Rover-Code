"""Audit every paired history before releasing a compact outcome table."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
from rover_replay.records import digest
from study_io import opencv

from . import archive, audit, ledger, reader
from .simulate import S


def collect(root, pilot=False, progress=None):
    if archive.PARTS != ledger.PARTS or reader.ARMS != ledger.ARMS:
        raise ValueError("controller comparison differs from the declared design")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    panels, manifests = {}, {}
    independent = set()
    primary = {}
    checks = 0
    start = perf_counter()
    for part in ledger.PARTS:
        store = archive.source(root, part, bank, pilot)
        manifests[part] = store.inventory()[1]
        rows = []
        for row, raw in store.read():
            i = row["index"]
            table, origin, control = audit.trial(store.recipe, bank, row, raw)
            if part in ("combined", "ordinary"):
                if origin in independent:
                    raise ValueError("independent road reused")
                independent.add(origin)
                if part == "combined":
                    primary[i] = (origin, control)
            else:
                if origin != primary[i][0]:
                    raise ValueError("unmatched intervention")
                if part != "changed":
                    if control != primary[i][1]:
                        raise ValueError("appearance changed the camera-free drive")
                    checks += 1
            rows.append(table)
            if progress is not None and (
                len(rows) % 32 == 0 or len(rows) == store.recipe["groups"]
            ):
                progress(part, len(rows), perf_counter() - start)
        panels[part] = rows
    files = ("ledger.py", "audit.py", "score.py", "REVIEW.md")
    origin = dict(
        manifests=manifests,
        protocol=store.recipe["protocol"],
        profiles=store.recipe["profiles"],
        trigger=archive.VERDICT,
        versions=store.recipe["versions"],
        scorer={k: digest(Path(__file__).with_name(k).read_bytes()) for k in files},
        independent=len(independent),
        appearance_checks=checks,
        requests=sum(map(len, panels.values())),
        decisions=sum(
            z["calls"]
            for panel in panels.values()
            for trial in panel
            for z in trial.values()
        ),
    )
    return ledger.export(panels), origin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data, origin = collect(
        args.root,
        args.pilot,
        lambda part, n, t: print(part, n, round(t, 1), flush=True),
    )
    print(ledger.save(args.out, data, origin, args.pilot, args.verify))


if __name__ == "__main__":
    main()
