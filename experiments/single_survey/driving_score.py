"""Rebuild the survey and motion decisions from the observations, then score physics."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import Callable
from pathlib import Path

import cv2
import numpy as np
from camera_tracking import audit, score as tracking
from corridor_study import choice, panel, score
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, seal
from trajectory_study.route import Route
from visual_motion import scene

from . import drive as D


@dataclass(frozen=True)
class Comparison:
    """One camera input and a fixed set of paired contour methods."""

    arms: tuple[str, ...] = D.ARMS
    pairs: tuple[tuple[str, str], ...] = (
        ("learned", "tuned"),
        ("learned", "single"),
        ("tuned", "single"),
    )
    store: Callable = D.store
    observation: str = "disparity"
    check_input: Callable | None = None


def replay(survey, arm, settings, row, x, observation="disparity"):
    if row["first"] != digest(x[observation].tobytes()):
        raise ValueError("different departure image")
    plan, data = survey.plan(
        arm, Route(**row["reference"]), x["origin"], x[observation], settings
    )
    summary = row["arms"][D.METHOD]["summary"]
    expected = dict(
        declined=plan.held,
        rerouted=plan.changed,
        knots_m=list(plan.knots) if plan.knots is not None else None,
        raised_cells=plan.raised,
        clearance_m=plan.chosen_gap,
        nominal_m=plan.original_gap,
        eligible=plan.eligible,
        candidates=plan.candidates,
        coverage=plan.support,
        demand_m=plan.demand,
    )
    if (
        any(summary[k] != v for k, v in expected.items())
        or any(not np.array_equal(x[k], v) for k, v in data.items())
        or (plan.held and summary["hold_reason"] != plan.reason)
        or (not plan.held and not np.array_equal(x["feedback"][0], x["origin"]))
    ):
        raise ValueError("recorded departure does not follow from observation")
    n, p = audit.inspect(D.METHOD, row, x, None, settings.taper)
    if n != p:
        raise ValueError("missing response forecast")
    return n


def check_pair(origins, outputs, x, row, observation="disparity"):
    i = row["index"]
    origin = scene.identify(
        [
            x["origin"],
            x["poses"][0],
            x["up"],
            x["gyro"][0],
            x["disparity"],
            x["support"],
            x[observation],
        ]
    )
    if origins.setdefault(i, origin) != origin:
        raise ValueError("unpaired course inputs")
    k = i, tuple(row["arms"][D.METHOD]["summary"]["knots_m"] or ())
    result = (
        row["arms"][D.METHOD]["fingerprint"],
        row["views"],
        scene.identify(
            [x[key] for key in sorted(x) if key not in D.EXTRA and key != observation]
        ),
    )
    if outputs.setdefault(k, result) != result:
        raise ValueError("same reference produced a different drive")
    return k[1]


def transitions(x, y):
    effects = {
        k: tracking.counts(x[k], y[k]) for k in ("success", "strike", "declined")
    }
    avoided = ~x["strike"] & y["strike"]
    effects.update(
        avoided_parked=np.flatnonzero(avoided & x["declined"]).tolist(),
        avoided_arrived=np.flatnonzero(avoided & x["success"]).tolist(),
        new_strike_from_start=np.flatnonzero(x["strike"] & y["declined"]).tolist(),
        path_changes=int(
            sum(u != v for u, v in zip(x["path"], y["path"], strict=True))
        ),
    )

    def values(g):
        return {k: g[k] for k in ("success", "declined", "strike", "rerouted")}

    return dict(events=effects, **paired(values(x), values(y)))


def analyze(root, part, survey, native, progress=None, *, comparison=Comparison()):
    origins, outputs, groups, sources, replayed, stats = {}, {}, {}, {}, {}, {}
    overlap = []
    for arm in comparison.arms:
        repo = comparison.store(root, part, arm, survey, native)
        sources[arm] = repo.inventory()[1]
        settings = choice.Settings(**repo.recipe["settings"])
        rows = []
        paths = []
        times = 0
        for row, raw in repo.read():
            x = {k: v[0] for k, v in raw.items()}
            times += replay(survey, arm, settings, row, x, comparison.observation)
            v, _, _ = tracking.arrival(repo.recipe, D.METHOD, row, x, settings)
            c, _ = D.sim.course(repo.recipe["seed"], part, row["index"])
            if not np.array_equal(x["origin"], x["poses"][0] + c.poses[0]):
                raise ValueError("reported origin differs from the measured pose")
            if arm == comparison.arms[0]:
                if comparison.check_input:
                    comparison.check_input(repo.recipe, row, x)
                margin = panel.terminal_margin(c)
                overlap.append(margin is not None and margin <= 0)
            v["cells"] = int(x["raised"].sum())
            rows.append(v)
            paths.append(check_pair(origins, outputs, x, row, comparison.observation))
        data = {k: np.asarray([v[k] for v in rows]) for k in rows[0]}
        stats[arm] = dict(
            **score.summarize(data, np.asarray(overlap)),
            contacts=np.flatnonzero(data["strike"]).tolist(),
            raised_cells=int(data["cells"].sum()),
        )
        groups[arm] = dict(**data, path=paths)
        replayed[arm] = times
        if progress:
            progress(
                str(
                    (
                        part,
                        arm,
                        times,
                        stats[arm]["success"],
                        stats[arm]["strike"],
                        stats[arm]["declined"],
                    )
                )
            )
    diffs = {
        a + "_vs_" + b: transitions(groups[a], groups[b]) for a, b in comparison.pairs
    }
    common = np.logical_and.reduce([g["strike"] for g in groups.values()])
    return dict(
        sources=sources,
        n=len(origins),
        replayed=replayed,
        unique_paths=len(outputs),
        arms=stats,
        differences=diffs,
        common_contacts=np.flatnonzero(common).tolist(),
        terminal_overlap=int(sum(overlap)),
    )


def run(folder, root, out, *, pilot=False, portable=False, verify=False, progress=None):
    survey = D.Survey.open(folder, pilot)
    parts = {k: analyze(root, k, survey, not portable, progress) for k in D.PARTS}
    doc = dict(
        format="survey-drives-1",
        scope="synthetic",
        pilot=pilot,
        selection=survey.key,
        code={
            p.name: digest(p.read_bytes())
            for p in (Path(__file__), Path(audit.__file__), Path(tracking.__file__))
        },
        primary=["combined", "learned", "tuned"],
        parts=parts,
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed drive results")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--portable", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
