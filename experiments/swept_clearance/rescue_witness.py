"""Measure actual wheel contact on every new conditional departure after scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stop_replay.recorder import Recorder, THRESHOLD_N

from . import crossing, drive, ledger_export, replay, rescue_study as study, score


class WheelProbe(Recorder):
    """Observe only tire-to-block pairs. Leave the strike detector unchanged."""

    def simulate(self, commands):
        self.patch_forces = {}
        self.blocks = {
            self.model.geom(f"patch_{i}").id for i in range(len(self.scene.patches))
        }
        return super().simulate(commands)

    def contacts(self, samples, i, j):
        super().contacts(samples, i, j)
        time = i * replay.viewer.PERIOD_MS + j * self.scene.step_ms
        for k, (a, b) in enumerate(self.data.contact.geom):
            if a in self.blocks:
                a, b = b, a
            if b not in self.blocks or a not in self.tires:
                continue
            replay.viewer.mj.mj_contactForce(self.model, self.data, k, self.force)
            normal = float(self.force[0])
            if normal <= THRESHOLD_N:
                continue
            key = self.model.geom(int(a)).name, self.model.geom(int(b)).name
            touch = self.patch_forces.setdefault(
                key, dict(tire=key[0], obstacle=key[1], first_ms=time, peak_n=0.0)
            )
            touch["last_ms"] = time
            if normal > touch["peak_n"]:
                touch.update(
                    peak_n=normal,
                    peak_ms=time,
                    point_m=self.data.contact.pos[k].tolist(),
                )


def measure(course, raw, expected):
    rig = WheelProbe(course.ground, replay.viewer.Motor(**course.motor))
    log = rig.simulate(raw["commands"])
    if log.key != expected or not np.array_equal(log.contact.peak, raw["peak"]):
        raise ValueError("changed force trace while measuring wheel contacts")
    obstacles = crossing.inspect(course, raw, expected)
    closest = min((x["nearest"] for x in obstacles), key=lambda r: r["gap_m"])
    return dict(
        tires=list(rig.patch_forces.values()),
        closest={k: closest[k] for k in ("ms", "gap_m", "component")},
    )


def inspect(bank, root, name, report):
    repo = study.survey_store(bank, root, name)
    screens = list(repo.read())
    lookup = study.audit_survey(bank, repo.recipe, screens)
    jobs = study.schedule(screens)
    trials = study.trial_store(repo, jobs)
    source = report["sources"][name]
    if (
        source["screen"] != repo.inventory()[1]
        or source["trials"] != trials.inventory()[1]
    ):
        raise ValueError("changed paired records")
    views = {}
    for job, (entry, arrays) in zip(jobs, trials.read(), strict=True):
        index, arm = job
        if job != (entry["road"], entry["source"]):
            raise ValueError("different drive order")
        screen, data = screens[index]
        if screen["search"]["reason"] != "released" or arm == "selected":
            continue
        course, _, plans = lookup(index)
        record = entry["record"]
        raw = {k: v[0] for k, v in arrays.items()}
        score.check_route(*plans[arm], record, raw)
        event = record["arms"][drive.previous.METHOD]
        run, fixture = replay.run(course, arm, event, raw)
        label = f"{name}/{index}"
        if arm == "candidate":
            if not event["summary"]["declined"] or label in views:
                raise ValueError("expected a held original")
            view = plans["rescue"][2]
            route = course.route.sample(np.arange(drive.previous.S.route.LENGTH + 1))[0]
            views[label] = dict(
                block=name,
                index=index,
                part=repo.recipe["part"],
                seed=repo.recipe["seed"],
                fixture=fixture,
                request=route.round(6).tolist(),
                runs=[run],
                survey=dict(
                    drive.describe(view),
                    frame="parked",
                    start=raw["poses"][0].tolist(),
                    origin=data["origin"].tolist(),
                    pair=[replay.png(x) for x in data["pair"]],
                    forecast=view.forecast.round(6).tolist(),
                ),
                search=screen["search"],
            )
        elif arm == "rescue":
            item = views[label]
            if fixture != item["fixture"] or event["summary"]["declined"]:
                raise ValueError("changed physical fixture or missing start")
            item["runs"].append(run)
            item["measured"] = dict(
                id=label,
                outcome=ledger_export.status(event["summary"]),
                strike_ms=run["contact"]["first_ms"],
                key=run["key"],
                **measure(course, raw, run["key"]),
            )
        else:
            raise ValueError("invalid conditional comparison")
    return list(views.values())


def build(bank, root, score_bytes):
    report = parse(score_bytes)
    if (
        report["format"] != "swept-rescue-results-1"
        or report["pilot"]
        or report["gate"] != bank.key
    ):
        raise ValueError("expected complete conditional score")
    courses = [c for name in study.BLOCKS for c in inspect(bank, root, name, report)]
    labels = report["combined"]["incremental"]
    readings = [c["measured"] for c in courses]
    for r, trial in zip(readings, labels, strict=True):
        if (
            r["id"] != trial["id"]
            or (r["outcome"] == "arrival") != trial["after"]["success"]
            or (r["strike_ms"] is not None) != trial["after"]["strike"]
        ):
            raise ValueError("different release outcomes")
    summary = dict(
        format="swept-wheel-check-1",
        scope="synthetic",
        source=digest(score_bytes),
        solve_ms=2,
        threshold_n=THRESHOLD_N,
        cases=readings,
    )
    view = dict(
        format="swept-rescue-view-1",
        scope="synthetic",
        source=digest(score_bytes),
        sampleMs=replay.viewer.PERIOD_MS,
        stepMs=2,
        thresholdN=THRESHOLD_N,
        wheels=replay.viewer.WHEEL_BODIES,
        courses=courses,
    )
    return summary, view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study.arguments(parser)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--view", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        parser.error("requires the E and F comparison")
    summary, view = build(study.Study.open(args), args.out, args.scores.read_bytes())
    for path, content in ((args.output, summary), (args.view, view)):
        if path is None:
            continue
        data = canonical(content) + b"\n"
        if args.verify:
            if data != path.read_bytes():
                raise ValueError("different wheel witness")
        else:
            seal(path, data)
        print(len(data), digest(data))


if __name__ == "__main__":
    main()
