"""Keep the initial failed clock selection and score a separate family of drift models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from ..exposure_transfer import capture
from ..sky import observations
from ..trails import record, timing
from . import calibration as c, clocks, drift


def estimate(episode, method):
    reader = drift.Reader(episode.stamps[0], episode.initial, method)
    axes = episode.initial
    z = [0.0]
    for stamp, delta, packet in zip(
        episode.stamps[1:], episode.turns, episode.packets, strict=True
    ):
        change = reader.step(stamp, delta, packet)
        if not np.array_equal(delta[:3, 3], change[:3, 3]):
            raise ValueError("changed visual translation")
        z.append(z[-1] + axes[2] @ delta[:3, 3])
        axes = axes @ change[:3, :3]
    return c.Estimate(np.asarray(z), np.zeros(len(z)), reader.diagnostics())


def select(scores):
    names = ("steady", *drift.NAMES)
    if set(scores) != set(map(str, clocks.TRAIN)) or any(
        set(row) != set(names) for row in scores.values()
    ):
        raise ValueError("incomplete drift validation")
    values = {k: [scores[str(n)][k]["loss"] for n in clocks.TRAIN] for k in names}
    if any(not np.isfinite(x) or x < 0 for row in values.values() for x in row):
        raise ValueError("invalid drift loss")
    costs = {k: float(np.mean(row)) for k, row in values.items()}
    best = min(drift.NAMES, key=costs.__getitem__)
    wins = sum(a < b for a, b in zip(values[best], values["steady"], strict=True))
    return dict(
        primary=best,
        costs=costs,
        wins=wins,
        qualified=wins >= 2 and costs[best] <= 0.95 * costs["steady"],
    )


def sources():
    return dict(
        calibration=c.sources(),
        program=digest(Path(__file__).read_bytes()),
        drift=digest(Path(drift.__file__).read_bytes()),
    )


def validate(root, prior, folder, calibration, *, verify=False):
    fit, _ = c.frozen(folder, calibration)
    histories, _, key = clocks.calibrate(root, prior, folder, verify=True)
    if key != fit["clock"]:
        raise ValueError("different timing source")
    tests = {}
    diagnostics = {}
    for n, parts in histories.items():
        launch = observations.launch(root, record.route(n).first)
        episode = [ep for p in parts if (ep := c.Episode.begin(p, launch)) is not None]
        _, gps = record.route(n).reference(root)
        records = [(ep, c.segments(ep, gps)) for ep in episode]
        baseline = c.metrics(c.residuals(records, c.observer.Options())[0])
        if baseline != fit["validation"][str(n)]["steady"]:
            raise ValueError("lost the original control")
        results = {"steady": baseline}
        usage = {}
        for method in drift.NAMES:
            terms = {m: [] for m in c.LENGTHS}
            counts = []
            for ep, legs in records:
                if not legs:
                    continue
                trial = estimate(ep, method)
                counts.append(trial.diagnostics)
                for m, indices in legs.items():
                    terms[m].append(indices.errors(trial))
            values = c.metrics({m: np.concatenate(x, axis=0) for m, x in terms.items()})
            if any(
                row["n"] != baseline["legs"][m]["n"]
                for m, row in values["legs"].items()
            ):
                raise ValueError("changed vertical support")
            results[method] = values
            usage[method] = counts
        tests[str(n)] = results
        diagnostics[str(n)] = usage
        print(n, {k: round(v["loss"], 5) for k, v in results.items()}, flush=True)
    winner = select(tests)
    print(winner)
    return capture.write(
        folder / "drift.json",
        dict(
            format="gravity-drift-1",
            calibration=calibration,
            code=sources(),
            tests=tests,
            diagnostics=diagnostics,
            choice=winner,
            earlier=fit["selection"],
        ),
        verify,
    )


def frozen(folder, expected):
    raw = (folder / "drift.json").read_bytes()
    obj = parse(raw)
    fit, models = c.frozen(folder, obj["calibration"])
    if (
        not expected
        or digest(raw) != expected
        or obj["format"] != "gravity-drift-1"
        or canonical(obj) != raw
        or obj["code"] != sources()
        or obj["choice"] != select(obj["tests"])
        or obj["earlier"] != fit["selection"]
    ):
        raise ValueError("unbound drift model")
    return obj, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--calibration", required=True)
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    print(validate(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
