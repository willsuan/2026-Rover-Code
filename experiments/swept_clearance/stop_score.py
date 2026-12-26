"""Compare permanent simulated stops with every original request retained."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stop_replay import recorder
from . import drive, stop_trial, warning, warning_score


def contrast(rows, control):
    """A stop can remove or introduce contact. It cannot earn an arrival."""
    cut_ids, lost, removed, added, prefix, after = [], [], [], [], [], []
    unsettled = nuisance = unchanged = 0
    travel = []
    for e in rows:
        t = e["schedule"][control]
        if t is None:
            unsettled += int(e["unsettled"])
            continue
        if e["declined"]:
            raise ValueError("intervention on decline")
        label = e["id"]
        r = e["trials"][str(t)]
        cut_ids.append(label)
        travel.append(r["travel_after_m"])
        unsettled += int(r["unsettled"])
        unchanged += int(not r["changed"])
        prior = e["first_ms"] is not None
        struck = r["first_ms"] is not None
        nuisance += int(not prior)
        if e["success"]:
            lost.append(label)
        if prior and not struck:
            removed.append(label)
        if struck and not prior:
            added.append(label)
        if r["prefix_strike"]:
            if r["first_ms"] != e["first_ms"] or not prior or e["first_ms"] > t:
                raise ValueError("changed prefix strike")
            prefix.append(label)
        elif struck:
            if r["first_ms"] < t:
                raise ValueError("unaccounted prefix strike")
            after.append(label)
    return dict(
        cuts=len(cut_ids),
        unchanged_demand=unchanged,
        nuisance=nuisance,
        success=sum(e["success"] for e in rows) - len(lost),
        strike=sum(e["first_ms"] is not None for e in rows) - len(removed) + len(added),
        unsettled=unsettled,
        lost=lost,
        removed=removed,
        added=added,
        prefix_strikes=prefix,
        post_cut_strikes=after,
        median_travel_after_m=float(np.median(travel)) if travel else None,
    )


def summarize(rows):
    if len({e["id"] for e in rows}) != len(rows):
        raise ValueError("duplicate request")
    declined = sum(e["declined"] for e in rows)
    return dict(
        original=dict(
            requests=len(rows),
            departures=len(rows) - declined,
            declined=declined,
            success=sum(e["success"] for e in rows),
            strike=sum(e["first_ms"] is not None for e in rows),
            unsettled=sum(e["unsettled"] for e in rows),
        ),
        interventions={k: contrast(rows, k) for k in stop_trial.CONTROLS},
    )


def block(repo, expected, passive):
    spec = repo.recipe
    rows = {k: [] for k in warning_score.OPTIONS}
    evidence = {k: [] for k in rows}
    for package, arrays in repo.read():
        label = f"{spec['block']}/{package['index']}"
        boxes = package["cases"]["candidate"]["sweep"]["boxes"]
        for name in rows:
            j = spec["arms"].index(name)
            summary = package["cases"][name]["arms"][drive.previous.METHOD]["summary"]
            raw = {k: v[j] for k, v in arrays.items()}
            sensors = {
                k: raw[k]
                for k in ("intended", "origin", "applied", "feedback", "motion")
            }
            monitor, stream = warning_score.observations(
                sensors, boxes, summary["original"]["decisions"]
            )
            alerts = warning.first_alerts(stream)
            scheduled = stop_trial.schedule(alerts)
            # Look up outcomes only after fixing the interventions.
            ref = warning_score.outcome(label, monitor.available, alerts, summary)
            evidence[name].append(ref)
            course, _ = drive.previous.S.course(
                spec["seed"], spec["part"], package["index"]
            )
            original, trials = stop_trial.interventions(course, raw, scheduled)
            rows[name].append(
                dict(
                    id=label,
                    declined=ref["declined"],
                    success=ref["success"],
                    first_ms=ref["hit_ms"],
                    peak_n=summary["impact"]["peak_n"],
                    unsettled=stop_trial.unsettled(raw["end_twist"]),
                    key=None if original is None else original.key,
                    schedule=scheduled,
                    trials={str(t): trial.measure() for t, trial in trials.items()},
                )
            )
    for name, records in rows.items():
        baseline = summarize(records)["original"]
        if any(expected["arms"][name][k] != v for k, v in baseline.items()):
            raise ValueError("different original score")
        if passive["arms"][name] != warning_score.summarize(evidence[name]):
            raise ValueError("different passive signal history")
    return rows


def run(setup, root, scores, warnings, progress=None):
    reference, passive = parse(scores), parse(warnings)
    if (
        reference["format"] != "swept-results-1"
        or reference["residuals"] != setup.key
        or passive["format"] != "swept-warning-results-1"
        or passive["score"] != digest(scores)
        or passive["smoke"] != reference["smoke"]
        or passive["script"] != digest(Path(warning_score.__file__).read_bytes())
        or passive["detector"] != digest(Path(warning.__file__).read_bytes())
    ):
        raise ValueError("different warning study")
    smoke = reference["smoke"]
    pooled = {k: [] for k in warning_score.OPTIONS}
    conditions, trials = {}, {}
    for name in drive.SMOKE if smoke else drive.CONDITIONS:
        repo = drive.store(root, name, setup)
        if repo.inventory()[1] != reference["sources"][name]:
            raise ValueError("different observation archive")
        stage = passive["conditions"][name]
        rows = block(repo, reference["conditions"][name], stage)
        conditions[name] = dict(
            stage=stage["stage"], arms={k: summarize(v) for k, v in rows.items()}
        )
        trials[name] = {k: [e for e in v if e["trials"]] for k, v in rows.items()}
        if name in warning_score.SUPPLEMENT:
            for k, v in rows.items():
                pooled[k].extend(v)
        if progress:
            progress(name)
    return dict(
        format="swept-stop-results-1",
        scope="synthetic",
        smoke=smoke,
        score=digest(scores),
        warnings=digest(warnings),
        conditions=conditions,
        trials=trials,
        combined_acd=None if smoke else {k: summarize(v) for k, v in pooled.items()},
        procedure={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (recorder, stop_trial)
        },
        protocol=digest(Path(__file__).with_name("STOP_PROTOCOL.md").read_bytes()),
        script=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("scores", type=Path)
    p.add_argument("warnings", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(
            run(
                drive.Setup.open(args),
                args.out,
                args.scores.read_bytes(),
                args.warnings.read_bytes(),
                lambda name: print(name, flush=True),
            )
        )
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("different stopping outcomes")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
