"""Evaluate route arbitration with complete paired trajectories for both choices."""

from __future__ import annotations

import argparse
from pathlib import Path

from corridor_study import paths
from rover_replay.records import canonical, digest, parse, seal

from . import drive, gate, gate_fit, planner, results, score


OPTIONS = ("selected", "candidate")
PRIMARY = ("C", "D")
STRESS = ("changed", "test", "bands", "soft")


def block(repo, setup, weights):
    spec = repo.recipe
    records = {name: [] for name in (*OPTIONS, *gate.RULES)}
    if len({drive.method(name, setup.suite) for name in OPTIONS}) != 1:
        raise ValueError("unmatched controller")
    for package, arrays in repo.read():
        route = paths.Route(**package["cases"]["selected"]["reference"])
        # Finish every choice using only the shared pre-drive evidence.
        origin = arrays["origin"][0]
        plans = drive.survey(route, origin, arrays["pair"][0], setup, OPTIONS)
        decisions = gate.evaluate(
            route,
            origin,
            plans["selected"][0],
            plans["candidate"][2],
            setup.residuals,
            weights,
        )
        # Both options were already executed from this exact paired start.
        for name in OPTIONS:
            row = package["cases"][name]
            j = spec["arms"].index(name)
            raw = {k: v[j] for k, v in arrays.items()}
            score.check_route(*plans[name], row, raw)
            cfg = planner.CFG if name == "candidate" else setup.settings
            outcome, _, _ = score.tracking.arrival(
                spec, drive.previous.METHOD, row, raw, cfg
            )
            info = row["arms"][drive.previous.METHOD]["summary"]
            records[name].append(
                dict(
                    id=f"{spec['block']}/{package['index']}",
                    source=name,
                    outcome=outcome,
                    reason=info["hold_reason"],
                    impact=info["impact"],
                    sweep=row["sweep"],
                    probe=None,
                )
            )
        for name in gate.RULES:
            records[name].append(records[decisions[name]][-1])
    return records


def compact(rows):
    summary = results.summarize(rows)
    summary["contacts"] = [event["id"] for event in summary["contacts"]]
    return summary


def table(records):
    learn = records["learned"]
    return dict(
        arms={name: compact(rows) for name, rows in records.items()},
        earlier={
            name: [row["id"] for row in records[name] if row["source"] == "selected"]
            for name in gate.RULES
        },
        learned_minus={
            name: results.compare(learn, rows)
            for name, rows in records.items()
            if name != "learned"
        },
        fallback_minus_candidate=results.compare(
            records["fallback"], records["candidate"]
        ),
    )


def verdict(primary):
    arms = primary["arms"]
    choice = arms["learned"]

    def better(reference):
        contrast = primary["learned_minus"][reference]["bootstrap"][
            "candidate_minus_reference"
        ]
        lower = contrast["success"]["interval95"][0]
        return lower > 0 and choice["strike"] <= arms[reference]["strike"]

    qualifies = (
        better("candidate")
        and choice["success"] >= arms["selected"]["success"]
        and choice["strike"] <= arms["selected"]["strike"]
    )
    return dict(qualifies=qualifies, learned_advantage=qualifies and better("fallback"))


def run(setup, root, model, report, progress=None):
    scores = parse(report)
    if scores["format"] != "swept-results-1" or scores["residuals"] != setup.key:
        raise ValueError("different primary result")
    smoke = scores["smoke"]
    weights, key = gate_fit.load(model, setup, smoke)
    pooled = {name: [] for name in (*OPTIONS, *gate.RULES)}
    conditions = {}
    for name in drive.SMOKE if smoke else (*PRIMARY, *STRESS):
        repo = drive.store(root, name, setup)
        if repo.inventory()[1] != scores["sources"][name]:
            raise ValueError("different paired drive archive")
        rows = block(repo, setup, weights)
        summary = table(rows)
        for original in OPTIONS:
            before = scores["conditions"][name]["arms"][original]
            expected = dict(before, contacts=[c["id"] for c in before["contacts"]])
            if summary["arms"][original] != expected:
                raise ValueError("earlier verdicts changed")
        conditions[name] = summary
        if name in PRIMARY:
            for rule in pooled:
                pooled[rule].extend(rows[rule])
        if progress:
            progress(name)
    primary = None if smoke else table(pooled)
    return dict(
        format="swept-gate-results-1",
        scope="synthetic",
        smoke=smoke,
        primary=primary,
        conditions=conditions,
        verdict=None if smoke else verdict(primary),
        score=digest(report),
        model=key,
        procedure={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (score, results, gate, gate_fit)
        },
        script=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    for name in ("model", "scores", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = run(
        drive.Setup.open(a),
        a.out,
        a.model,
        a.scores.read_bytes(),
        progress=lambda b: print(b, flush=True),
    )
    data = canonical(doc) + b"\n"
    if a.verify:
        if a.report.read_bytes() != data:
            raise ValueError("changed gate results")
    else:
        seal(a.report, data)
    print(doc["verdict"], digest(data))


if __name__ == "__main__":
    main()
