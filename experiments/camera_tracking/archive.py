"""Produce and independently regenerate exact action, observation and contact logs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
from rover_replay import local_motion
from rover_replay.records import digest, natural, parse
from study_io import blocks, driving
from trajectory_study import route
from visual_motion import archive as optics, cohort, profile, online, scene
from visual_response import evaluate, features, predict, response, window
from . import policy as Q, simulate as S

SEED = 830641
PILOT = 830678
FIELDS = {
    "up": ("f8", (3,)),
    "gyro": ("f8", (S.TICKS + 1, 3)),
    "images": ("f4", (route.LENGTH, 4, 14)),
    "quality": ("f4", (route.LENGTH, 8)),
    "motion": ("f4", (route.LENGTH, 3)),
    "feedback": ("f8", (S.COUNT, 3)),
    "offers": ("u1", (32,)),
    "predictions": ("u1", (32,)),
}


def load(paths, pilot):
    samples, weights, selection = paths
    models, raw = evaluate.select(samples, weights, pilot=pilot)
    if raw != selection.read_bytes():
        raise ValueError("changed development selection")
    record = parse(raw)
    if (
        not pilot
        and record["selection"] != parse(profile.PATH.read_bytes())["selection"]
    ):
        raise ValueError("camera observer differs from the predictive model input")
    model = models[record["chosen"]]
    return model, dict(selection=digest(raw), predictor=model.key, kind=model.kind)


def code():
    files = (
        Q,
        S,
        S.departure,
        S.flights,
        local_motion,
        online,
        profile,
        evaluate,
        features,
        response,
        predict,
        window,
    )
    return {
        **driving.sources(),
        **optics.dependencies(),
        **cohort.code(),
        **{m.__name__: digest(Path(m.__file__).read_bytes()) for m in files},
        "recorder": digest(Path(__file__).read_bytes()),
    }


def spec(part, method, network, *, pilot=False, native=True):
    if (
        part not in S.SIZES
        or method not in Q.ARMS
        or (network is not None) != (method in Q.NEURAL)
    ):
        raise ValueError("camera tracking experiment")
    if network is not None and (
        set(network) != {"selection", "kind", "predictor"}
        or network["kind"] not in features.KINDS
        or any(len(network[k]) != 64 for k in ("selection", "predictor"))
    ):
        raise ValueError("invalid network description")
    bank = S.setup(native)
    return dict(
        format="camera-tracking-1",
        scope="synthetic",
        pilot=pilot,
        seed=PILOT if pilot else SEED,
        part=part,
        groups=4 if pilot else S.SIZES[part],
        chunk=2 if pilot else 4,
        method=method,
        settings=asdict(bank.settings),
        camera=profile.PROFILE,
        local=local_motion.PROFILE,
        response=network,
        code=code(),
        versions=dict(
            opencv=cv2.__version__,
            numpy=np.__version__,
            mujoco=mujoco.mj_versionString(),
        ),
    )


def validate(raw, n):
    for k, (dtype, dims) in FIELDS.items():
        x = raw[k]
        if (
            x.shape != (n, 1, *dims)
            or x.dtype != np.dtype(dtype)
            or not np.isfinite(x).all()
        ):
            raise ValueError("corrupt tracking evidence " + k)
    driving.validate({k: v for k, v in raw.items() if k not in FIELDS}, n, ("trial",))


def produce(recipe, bank, model, index):
    method = recipe["method"]
    c, view, start, noise = S.scenario(recipe["seed"], recipe["part"], index, bank)
    sample = S.drive(c, view, start, noise, method, model)
    row, data = driving.collect(c, index, (method,), lambda k: sample.run)
    row.update(
        views=sample.views,
        lost=list(view.lost),
        optics=asdict(view.exposure),
        perturbations=scene.identify(noise),
    )
    data.update({k: x[None] for k, x in sample.evidence.items()})
    return row, data


def source(root, part, method, *, pilot=False):
    if part not in S.SIZES or method not in Q.ARMS:
        raise ValueError("camera archive")
    folder = root / method / part
    doc = parse((folder / "recipe.json").read_bytes())
    native = doc["settings"]["native"]
    if type(native) is not bool:
        raise ValueError("geometry backend")
    expected = spec(part, method, doc["response"], pilot=pilot, native=native)
    return blocks.Archive(folder, expected, validate)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("methods", nargs="+", choices=Q.ARMS)
    p.add_argument("--parts", nargs="+", choices=S.SIZES, default=list(S.SIZES))
    p.add_argument(
        "--response", type=Path, nargs=3, metavar=("SAMPLES", "WEIGHTS", "SELECTION")
    )
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--portable", action="store_true")
    a = p.parse_args()
    if (
        len(set(a.methods)) != len(a.methods)
        or len(set(a.parts)) != len(a.parts)
        or bool(a.response) != bool(set(a.methods) & set(Q.NEURAL))
    ):
        p.error("distinct conditions and a model for learned controllers only")
    model, network = load(a.response, a.pilot) if a.response else (None, None)
    bank = S.setup(not a.portable)
    for k in a.methods:
        neural = k in Q.NEURAL
        for part in a.parts:
            recipe = spec(
                part,
                k,
                network if neural else None,
                pilot=a.pilot,
                native=not a.portable,
            )
            repo = blocks.Archive(a.out / k / part, recipe, validate)
            count = natural(recipe["groups"], 1)
            key = repo.publish(
                lambda i: produce(recipe, bank, model if neural else None, i),
                verify=a.verify,
                progress=lambda n, t: print(k, part, n, count, round(t, 2), flush=True),
            )
            print(k, part, key, flush=True)


if __name__ == "__main__":
    main()
