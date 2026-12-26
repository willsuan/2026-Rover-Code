"""Exploratory precision contrasts after the continuous 5 mm comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest

from . import command_trial as T, continuous as P, trial

BOUNDS = (1, 2, 3, 4, 5, 10)


def summarize(errors):
    expected = len(next(iter(errors.values())))
    if not expected or any(len(values) != expected for values in errors.values()):
        raise ValueError("unpaired release results")
    inside = {
        name: {
            str(mm): [int(x is not None and x <= mm) for x in values] for mm in BOUNDS
        }
        for name, values in errors.items()
    }
    totals = {
        name: {k: sum(v) for k, v in data.items()} for name, data in inside.items()
    }
    paired = {}
    for name in ("analytic", "latent", "direct", "residual", "fused"):
        observed = [
            a - b
            for a, b in zip(errors["inverse"], errors[name], strict=True)
            if a is not None and b is not None
        ]
        differences = {
            k: summary.estimate(
                [a - b for a, b in zip(v, inside[name][k], strict=True)]
            )
            for k, v in inside["inverse"].items()
        }
        paired[name] = dict(
            both_verified=len(observed),
            error_mm=summary.estimate(observed, percent=False) if observed else None,
            hits_pp=differences,
        )
    return dict(starts=expected, hits=totals, inverse_minus=paired)


def score(rows):
    def miss(row, name):
        result = T.outcome(row, name)
        return result["error_mm"] if result and result["verified"] else None

    return summarize({k: [miss(row, k) for row in rows] for k in P.METHODS})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    b, models = T.read(a)
    groups, archives = {}, {}
    for part in ("matched", "appearance"):
        rows, archives[part] = T.load(a.root, part, b, models, a.pilot)
        groups[part] = score(rows)
        print(part, groups[part]["hits"]["inverse"])
    doc = dict(
        format="exploratory-release-precision-v1",
        scope="synthetic",
        approval=False,
        exploratory=True,
        pilot=a.pilot,
        archive=archives,
        models=models.key,
        source=digest(Path(__file__).read_bytes()),
        groups=groups,
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
