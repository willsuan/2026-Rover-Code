"""Fit an independent synthetic joint-to-tip survey for the optional arm check."""

import argparse
from pathlib import Path
from rover_replay.manip import calibration as C
from rover_replay.records import canonical, digest
from optical_release.reader import save

SEED = 433


def build():
    result = C.describe(C.fixture(SEED))
    return dict(
        format="auxiliary-arm-survey-v1",
        source="synthetic",
        approval=False,
        seed=SEED,
        fit=result,
        model=digest(Path(C.__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(save(a.output, canonical(build()) + b"\n", a.verify))


if __name__ == "__main__":
    main()
