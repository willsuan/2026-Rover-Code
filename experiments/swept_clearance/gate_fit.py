"""Fit the two-route selector on archived historical departures only."""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path

import numpy as np

from corridor_study import paths
from rover_replay.records import canonical, digest, parse, seal

from . import drive, gate, score


def identity(setup, smoke):
    root = Path(__file__).parent
    return dict(
        format="swept-gate-model-1",
        scope="synthetic",
        smoke=smoke,
        residuals=setup.key,
        stereo=setup.suite.survey.key,
        inputs=list(gate.INPUTS),
        procedure={
            name: digest((root / name).read_bytes())
            for name in ("gate.py", "gate_fit.py", "GATE_PROTOCOL.md")
        },
    )


def train(setup, archives, smoke=False):
    rows, labels, sources = [], [], {}
    for historical in ("combined", "repeat"):
        repo = drive.previous.store(archives, historical, "selected", setup.suite)
        sources[historical] = repo.inventory()[1]
        for row, arrays in islice(repo.read(), 4 if smoke else None):
            raw = {k: a[0] for k, a in arrays.items()}
            route = paths.Route(**row["reference"])
            plans = drive.survey(
                route, raw["origin"], raw["pair"], setup, ("selected", "candidate")
            )
            score.check_route(*plans["selected"], dict(row, sweep=None), raw)
            plan = plans["selected"][0]
            if plan.held:
                continue
            option = gate.inspect(
                route, raw["origin"], plan, plans["candidate"][2].boxes, setup.residuals
            )
            if option is None:
                raise ValueError("unsupported training route")
            outcome, _, _ = score.tracking.arrival(
                repo.recipe, drive.previous.METHOD, row, raw, setup.settings
            )
            rows.append(option.inputs())
            labels.append((outcome["success"], outcome["strike"]))
    y = np.asarray(labels, dtype=bool)
    weights = gate.fit(np.stack(rows), y)
    return dict(
        **identity(setup, smoke),
        sources=sources,
        departures=len(rows),
        arrivals=int(y[:, 0].sum()),
        strikes=int(y[:, 1].sum()),
        center=weights.center.tolist(),
        scale=weights.scale.tolist(),
        coefficients=weights.coefficients.tolist(),
    )


def load(path, setup, smoke):
    raw = path.read_bytes()
    doc = parse(raw)
    if raw != canonical(doc) + b"\n" or any(
        doc[k] != v for k, v in identity(setup, smoke).items()
    ):
        raise ValueError("different gate model")
    return gate.Weights(
        *(np.asarray(doc[k], dtype=float) for k in ("center", "scale", "coefficients"))
    ), digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("model", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    doc = train(drive.Setup.open(a), a.out, a.smoke)
    data = canonical(doc) + b"\n"
    if a.verify:
        if a.model.read_bytes() != data:
            raise ValueError("different fitted gate")
    else:
        seal(a.model, data)
    print(doc["departures"], doc["arrivals"], doc["strikes"], digest(data))


if __name__ == "__main__":
    main()
