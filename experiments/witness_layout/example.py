"""Generate one development placement with two paired layouts and fixed depth."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from optical_release import reader as R
from rover_replay.records import canonical
from . import trial as T, demo as D, single


def build(folder, verify):
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    layout, receipt = T.layouts()
    key = "both"
    row, data = T.evaluate("appearance", 10, b, True, profile, layout, collect=(key,))
    goal = row["plan"]["marker_mm"]
    read = row["measurements"][T.RAW]
    reports = {}
    archive = {}
    bank = single.U.Bank.build(False)
    for name in layout:
        archive[name] = D.record(
            folder,
            "example",
            name,
            row["observed"][name][key],
            data[name, key],
            read,
            goal,
            verify,
        )
        path = folder / archive[name]["capture_folder"]
        result = single.review(path, goal, "independent", bank)
        single.verify(result, archive[name]["review"])
        reports[name] = R.save(path / "single.json", canonical(result) + b"\n", verify)
    if archive["native"]["capture_sha256"] != archive["relocated"]["capture_sha256"]:
        raise ValueError("two different depth captures")
    return dict(
        format="witness-layout-example-v1",
        source="synthetic",
        approval=False,
        pilot=True,
        layout=receipt,
        marker_mm=goal,
        observations=archive,
        single=reports,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = build(a.folder, a.verify)
    print(
        R.save(a.folder / "index.json", canonical(result) + b"\n", a.verify),
        result["marker_mm"],
    )
    for name, record in result["observations"].items():
        print(name, record["review"]["methods"]["independent"])


if __name__ == "__main__":
    main()
