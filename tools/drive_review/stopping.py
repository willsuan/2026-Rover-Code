"""Restore paired zero-request counterfactuals and their original shared clock."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from swept_clearance import stop_example, stop_trial, warning
from . import export


def first_change(a, b):
    times = []
    for i in range(2):
        indices = np.flatnonzero(a[:, i] != b[:, i])
        times.append(int(indices[0]) * export.PERIOD_MS if len(indices) else None)
    return times


def cues(sensors):
    """Run the passive detector on only the completed command history."""
    monitor = warning.Monitor(
        np.asarray(sensors["intended"]), np.asarray(sensors["origin"]), sensors["boxes"]
    )
    samples = [
        monitor.observe(*sample)
        for sample in zip(
            sensors["applied"],
            sensors["feedback"],
            sensors["body_velocity"],
            strict=True,
        )
    ]
    alarms = warning.first_alerts(samples)
    at = next(t for t in samples if t.ms == alarms["twist"])
    # Discard readings after the intervention point. All branches share this cue.
    return alarms, dict(
        ms=at.ms,
        horizon=warning.HORIZON_MS,
        estimate=at.velocity.tolist(),
        gap=at.gaps_m["twist"],
        observed=[(t.ms, t.gaps_m["twist"]) for t in samples if t.ms <= at.ms],
    )


def bookcase(name):
    case = stop_example.load(road=name)
    known = case["expected"]
    alarms, signal = cues(case["sensors"])
    if alarms != known["alarms"]:
        raise ValueError("warning time changed")
    course, original = stop_example.reconstruct(case["simulator"])
    baseline, changes = stop_trial.interventions(
        course, original, stop_trial.schedule(alarms)
    )
    if not changes or baseline.key != known["reference"]:
        raise ValueError("different departure")
    if {str(t): trial.recording.key for t, trial in changes.items()} != known["cuts"]:
        raise ValueError("different intervention history")
    model = next(iter(changes.values())).model
    intended = np.asarray(case["sensors"]["intended"])[::5, :2]

    def strip(log, time=None, travel=None):
        source = export.package(
            model,
            log,
            log.key,
            "original" if time is None else f"cut-{time}",
            intended,
            alarm=signal["ms"],
            cut=time,
        )
        # Preserve all world transforms and the exact 2 ms contact clock.
        selected = {
            k: source[k]
            for k in (
                "poses",
                "requests",
                "motion",
                "impacts",
                "endpoint",
                "key",
                "cut",
                "contact",
            )
        }
        selected["travel"] = travel
        selected["servo"] = first_change(baseline.servo, log.servo)
        return selected

    runs = [strip(baseline)]
    for ms in (signal["ms"] + d for d in stop_trial.DELAYS):
        trial = changes[ms]
        data = trial.measure()
        if not data["changed"] or data["prefix_strike"]:
            raise ValueError("invalid counterfactual")
        runs.append(strip(trial.recording, ms, data["travel_after_m"]))
    return dict(
        name=name,
        fixture=export.fixture(model),
        goal=intended[-1].tolist(),
        source=stop_example.EXAMPLES[name][1],
        signal=signal,
        runs=runs,
    )


DELAY_GRID = "eea459e3d5337c69daadd8da29211988c67e68afccbafa8aec6a8eabd4e1c584"


def profiles(cases):
    """Each cell is the first measured strike timestamp or an explicit null."""
    recorded = stop_example.FIXTURE.parent / "evidence" / "delay_profile.csv"
    raw = recorded.read_bytes()
    if digest(raw) != DELAY_GRID:
        raise ValueError("changed delay profile")
    by_road = {case["name"]: case for case in cases}
    rows = []
    for item in csv.DictReader(raw.decode("ascii").splitlines()):
        source = by_road[item["road"]]
        if int(item["alarm_ms"]) != source["signal"]["ms"]:
            raise ValueError("warning time in delay grid")

        def stamp(k):
            return int(item[k]) if item[k] else None

        values = [stamp(f"delay_{i}_ms") for i in range(0, 601, 20)]
        original = stamp("original_ms")
        step = int(item["step_ms"])
        if item["change"] == "baseline" and step == 2:
            compare = [original] + [values[d // 20] for d in stop_trial.DELAYS]
            if [v["contact"]["first_ms"] for v in source["runs"]] != compare:
                raise ValueError("different contact outcomes")
        rows.append(
            dict(
                road=item["road"],
                step=step,
                change=item["change"],
                original=original,
                delays=values,
            )
        )
    return dict(source=DELAY_GRID, rows=rows)


def create():
    cases = [bookcase(k) for k in ("B/129", "D/172")]
    return dict(
        format="passive-braking-1",
        scope="selected-simulation",
        sample=export.PERIOD_MS,
        threshold=export.THRESHOLD_N,
        delay=list(stop_trial.DELAYS),
        cases=cases,
        grid=profiles(cases),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw = canonical(create())
    if args.verify:
        if args.out.read_bytes() != raw:
            raise ValueError("stop replay differed")
    else:
        seal(args.out, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
