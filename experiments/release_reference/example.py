"""Save a small synchronized recording from the separate development pilot."""

import argparse
from pathlib import Path
import cv2 as cv
from rover_replay.records import canonical
from optical_release import reader as R

from . import trial as T, observer as A, demo as D, fixture as F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--condition", choices=F.CASES, default="both")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    row, payload = T.evaluate(
        "matched",
        0,
        T.O.E.Readers.load(),
        True,
        A.Profile.issued(),
        collect=(a.condition,),
    )
    _, _, _, obs, eyes, z, images, q = payload[a.condition]
    slides = row["measurements"][T.RAW]["slides"]
    keys = D.write(
        a.folder, "pilot-recording", eyes, z, obs, slides, images, q, a.verify
    )
    goal = row["plan"]["marker_mm"]
    print(keys, R.save(a.folder / "goal.json", canonical(goal) + b"\n", a.verify))
    print("--marker-mm", *goal)


if __name__ == "__main__":
    main()
