"""Paired fixed-goal tracking with a common learned preflight and four predictors."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
from corridor_study import experiment, models, panel
from rover_replay.records import canonical, digest, natural, seal
from study_io import driving
from trajectory_study import planner, trials
from . import predict, cache

SEED = 954557
SIZES = {"test": 256, "lag": 192, "combined": 256}
ARMS = ("previous", "hybrid", "duo", "shared")


@dataclass(frozen=True)
class Set:
    suite: models.Suite
    networks: dict

    @classmethod
    def load(cls, a):
        s = models.Suite.load(
            a.prior, a.wheels, a.response, a.surfaces, native=not a.portable
        )
        nets = dict(
            previous=s.controls["previous"].motion, hybrid=s.controls["rolling"].motion
        )
        for k in ARMS[2:]:
            v = predict.Model.load(a.selectors / k, a.prior, a.response)
            if v.gate.kind != k:
                raise ValueError("wrong selector")
            nets[k] = v
        return cls(s, nets)

    def trial(self, c, name, session):
        return experiment.attempt(
            c,
            "detour",
            planner.Predictors(motion=self.networks[name]),
            cfg=self.suite.settings,
            mapper=self.suite.maps["learned"],
            session=session,
            controller="adaptive",
        )


def produce(root, setup, part, n, chunk, seed):
    if part not in SIZES:
        raise ValueError("tracking condition")
    args = panel.spec(
        part, n, chunk, seed, setup.suite.identities, setup.suite.settings
    )
    private = {
        p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(predict.__file__))
    }
    recipe = dict(
        args,
        format="motion-selector-feedback-1",
        groups=natural(n, 1, SIZES[part]),
        arms=list(ARMS),
        code=driving.sources(),
        selectors=cache.code(),
        modules=private,
        forecasts={k: v.identity for k, v in setup.networks.items()},
    )
    return driving.repository(root, recipe)


def case(store, i):
    spec = store.recipe
    return trials.course(spec["seed"], spec["part"], i)


def paired(store, setup, i):
    c = case(store, i)
    session = f"selector-{store.recipe['part']}-{store.recipe['seed']}-{i}"
    return driving.collect(c, i, ARMS, lambda key: setup.trial(c, key, session))


def run(a):
    setup = Set.load(a)
    reports = {}
    signs = {}
    for part in a.parts:
        n = a.count if a.count is not None else SIZES[part]
        store = produce(a.out, setup, part, n, a.chunk, a.seed)
        if a.score:
            signs[part] = store.inventory()[1]
            reports[part] = driving.report(
                driving.recompute(store, lambda i: case(store, i)), "shared"
            )
        else:
            result = store.publish(
                lambda i: paired(store, setup, i),
                verify=a.verify,
                progress=lambda k, s: print(f"{part} {k}/{n} in {s:.2f}s", flush=True),
            )
            print(result, flush=True)
    if a.score:
        if tuple(a.parts) != tuple(SIZES):
            raise ValueError("score all tracking panels in order")
        output = a.out / "results.json"
        raw = (
            canonical(
                dict(
                    format="motion-selector-feedback-report-1",
                    scope="synthetic",
                    sources=signs,
                    parts=reports,
                )
            )
            + b"\n"
        )
        if a.verify:
            if output.read_bytes() != raw:
                raise ValueError("tracking scores changed")
        else:
            seal(output, raw)
        print(digest(raw))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "wheels", "response", "surfaces", "selectors", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--portable", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--score", action="store_true")
    run(p.parse_args())
