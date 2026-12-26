"""Export alternate solver trajectories from the same pre-warning drive."""

from __future__ import annotations

import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, parse, seal

from . import drive, replay, stop_trial, warning, warning_score


def build(setup, root, source, warnings):
    doc, alerts = parse(source), parse(warnings)
    if (
        doc["format"] != "swept-clearance-view-1"
        or doc["scope"] != "synthetic"
        or doc["residuals"] != setup.key
        or alerts["format"] != "swept-warning-view-1"
        or alerts["source"] != digest(source)
        or alerts["detector"] != digest(Path(warning.__file__).read_bytes())
    ):
        raise ValueError("different warning source")
    cases = []
    for clip, signals in zip(doc["courses"], alerts["cases"], strict=True):
        name = clip["block"]
        label = f"{name}/{clip['index']}"
        spec, row, arrays, key = replay.fetch(setup, root, label)
        if signals["id"] != label or key != doc["sources"].get(name):
            raise ValueError("different replay case")
        course, _ = drive.previous.S.course(spec["seed"], spec["part"], clip["index"])
        boxes = row["cases"]["candidate"]["sweep"]["boxes"]
        runs = []
        for ref, alert in zip(clip["runs"], signals["runs"], strict=True):
            arm = ref["id"]
            j = spec["arms"].index(arm)
            summary = row["cases"][arm]["arms"][drive.previous.METHOD]["summary"]
            raw = {k: v[j] for k, v in arrays.items()}
            evidence = {
                k: raw[k]
                for k in ("intended", "origin", "applied", "feedback", "motion")
            }
            _, stream = warning_score.observations(
                evidence, boxes, summary["original"]["decisions"]
            )
            times = warning.first_alerts(stream)
            if (
                alert["id"] != arm
                or alert["key"] != ref["key"]
                or times != alert["controls"]
            ):
                raise ValueError("different passive warning")
            schedule = stop_trial.schedule(times)
            before, trials = stop_trial.interventions(course, raw, schedule)
            if before is not None and before.key != ref["key"]:
                raise ValueError("different reference key")
            views = []
            for ms, trial in trials.items():
                if replay.viewer.fixture(trial.model) != clip["fixture"]:
                    raise ValueError("different physical fixture")
                log = trial.recording
                view = replay.viewer.package(
                    trial.model,
                    log,
                    log.key,
                    f"cut_{ms}",
                    raw["intended"][::5, :2],
                    alarm=times["twist"],
                    cut=ms,
                )
                view["comparison"] = trial.measure()
                views.append(view)
            runs.append(dict(id=arm, key=ref["key"], cuts_ms=schedule, branches=views))
        cases.append(dict(id=label, runs=runs))
    return dict(
        format="swept-stop-view-1",
        scope="synthetic",
        source=digest(source),
        warnings=digest(warnings),
        sample_ms=20,
        solve_ms=2,
        cases=cases,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("replay", type=Path)
    p.add_argument("warnings", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(
            build(
                drive.Setup.open(args),
                args.out,
                args.replay.read_bytes(),
                args.warnings.read_bytes(),
            )
        )
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("different stop replay")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
