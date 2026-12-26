"""Score the registered passive warning on replay-verified controller observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from . import drive, score, warning


OPTIONS = ("selected", "candidate")
SUPPLEMENT = ("A", "C", "D")
STAGES = {"B": "development", "A": "supplement", "C": "supplement", "D": "independent"}
BINS = ("timely", "early", "late", "miss")


def grade(hit_ms, first_ms):
    if first_ms is None or first_ms >= hit_ms:
        return "miss"
    lead = hit_ms - first_ms
    if lead > warning.HORIZON_MS:
        return "early"
    if lead >= warning.INTERVAL_MS:
        return "timely"
    return "late"


def outcome(label, available, alerts, summary):
    hit = summary["impact"]["first_ms"]
    declined = summary["declined"]
    success = summary["no_contact_success"]
    if declined and (
        success or hit is not None or any(x is not None for x in alerts.values())
    ):
        raise ValueError("impossible departure status")
    if hit is not None and success:
        raise ValueError("successful strike")
    if set(alerts) != set(warning.RULES):
        raise ValueError("missing warning rule")
    return dict(
        id=label,
        available=available,
        declined=declined,
        success=success,
        hit_ms=hit,
        alerts=alerts,
    )


def summarize(rows):
    departing = [e for e in rows if not e["declined"]]
    hits = [e for e in departing if e["hit_ms"] is not None]
    unstruck = [e for e in departing if e["hit_ms"] is None]
    controls = {}
    for name in warning.RULES:
        nuisance = [e for e in unstruck if e["alerts"][name] is not None]
        incidents = []
        for e in hits:
            hit, first = e["hit_ms"], e["alerts"][name]
            incidents.append(
                dict(
                    id=e["id"],
                    hit_ms=hit,
                    first_ms=first,
                    lead_ms=None if first is None else hit - first,
                    grade=grade(hit, first),
                )
            )
        controls[name] = dict(
            **{k: sum(e["grade"] == k for e in incidents) for k in BINS},
            incidents=incidents,
            nuisance=len(nuisance),
            nuisance_on_success=sum(e["success"] for e in nuisance),
            nuisance_ms={e["id"]: e["alerts"][name] for e in nuisance},
        )
    return dict(
        requests=len(rows),
        departures=len(departing),
        declined=len(rows) - len(departing),
        no_geometry=sum(not e["available"] for e in departing),
        success=sum(e["success"] for e in departing),
        strike=len(hits),
        unstruck=len(unstruck),
        controls=controls,
    )


def observations(archive, boxes, calls):
    monitor = warning.Monitor(archive["intended"], archive["origin"], boxes)
    records = warning.readings(
        monitor,
        applied=archive["applied"],
        feedback=archive["feedback"],
        motion=archive["motion"],
        calls=calls,
    )
    return monitor, records


def block(repo, expected):
    spec = repo.recipe
    cases = {name: [] for name in OPTIONS}
    count = 0
    for package, arrays in repo.read():
        label = f"{spec['block']}/{package['index']}"
        # The same pre-departure stereo evidence, independently replayed
        # by score.py, is available even on the earlier planner's drive.
        boxes = package["cases"]["candidate"]["sweep"]["boxes"]
        for name in spec["arms"]:
            row = package["cases"][name]
            summary = row["arms"][drive.previous.METHOD]["summary"]
            calls = summary["original"]["decisions"]
            count += calls
            if name not in OPTIONS:
                continue
            j = spec["arms"].index(name)
            sensors = {
                k: arrays[k][j]
                for k in ("intended", "origin", "applied", "feedback", "motion")
            }
            monitor, records = observations(sensors, boxes, calls)
            alerts = warning.first_alerts(records)
            # The detector is finished before consulting the force label.
            case = outcome(label, monitor.available, alerts, summary)
            hit = case["hit_ms"]
            ticks, substeps = np.nonzero(arrays["peak"][j] > 1.0)
            first = int(20 * ticks[0] + 2 * substeps[0]) if len(ticks) else None
            if first != hit or case["declined"] != (calls == 0):
                raise ValueError("different contact or callback count")
            cases[name].append(case)
    for name, rows in cases.items():
        totals = summarize(rows)
        old = expected["arms"][name]
        if any(
            totals[k] != old[k]
            for k in ("requests", "departures", "declined", "success", "strike")
        ):
            raise ValueError("different departure ledger")
        strikes = {e["id"]: e["hit_ms"] for e in rows if e["hit_ms"] is not None}
        if strikes != {e["id"]: e["impact"]["first_ms"] for e in old["contacts"]}:
            raise ValueError("different strike ledger")
    return cases, count


def run(setup, root, report, progress=None):
    scores = parse(report)
    if (
        scores["format"] != "swept-results-1"
        or scores["residuals"] != setup.key
        or scores["scorer"] != digest(Path(score.__file__).read_bytes())
    ):
        raise ValueError("different primary scoring procedure")
    smoke = scores["smoke"]
    conditions, checked = {}, 0
    pooled = {name: [] for name in OPTIONS}
    for name in drive.SMOKE if smoke else drive.CONDITIONS:
        repo = drive.store(root, name, setup)
        if repo.inventory()[1] != scores["sources"][name]:
            raise ValueError("different paired observation archive")
        rows, callbacks = block(repo, scores["conditions"][name])
        checked += callbacks
        conditions[name] = dict(
            stage="smoke" if smoke else STAGES.get(name, "stress"),
            arms={k: summarize(v) for k, v in rows.items()},
        )
        if name in SUPPLEMENT:
            for k, v in rows.items():
                pooled[k].extend(v)
        if progress:
            progress(name)
    if checked != scores["checked_decisions"]:
        raise ValueError("different audit count")
    return dict(
        format="swept-warning-results-1",
        scope="synthetic",
        smoke=smoke,
        score=digest(report),
        conditions=conditions,
        combined_acd=None if smoke else {k: summarize(v) for k, v in pooled.items()},
        detector=digest(Path(warning.__file__).read_bytes()),
        protocol=digest(Path(__file__).with_name("WARNING_PROTOCOL.md").read_bytes()),
        script=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("scores", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(
            run(
                drive.Setup.open(args),
                args.out,
                args.scores.read_bytes(),
                lambda name: print(name, flush=True),
            )
        )
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("different passive warning result")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
