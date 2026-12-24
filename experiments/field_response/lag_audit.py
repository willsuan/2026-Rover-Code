"""Sensitivity of the *training* fit to the lag search and motion regime."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import seal, digest, canonical
from . import chassis as C, data as D


def measure(root):
    out = {}
    for robot in D.ROBOTS:
        train = D.load(root, robot, "fit")
        q = train.request
        f, w = C.demand(q)
        turning = abs(w[:, -1]) * q.robot.width >= abs(f[:, -1])
        choices = {}
        for label, ix in [
            ("all", np.ones(len(f), bool)),
            ("turn", turning),
            ("forward", ~turning),
        ]:
            signals = C.Signals.build(q.take(ix))
            losses = [C.solve(signals, train.target[ix], d)[0] for d in C.DELAYS]
            choices[label] = dict(
                n=int(ix.sum()), losses=losses, best=C.DELAYS[np.argmin(losses)]
            )
        out[robot] = choices
    return dict(table=out, delays=C.DELAYS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw = canonical(measure(args.data)) + b"\n"
    if args.verify:
        if raw != args.out.read_bytes():
            raise ValueError("lag audit differs")
    else:
        seal(args.out, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
