"""Verify stereo evidence, replay the route and score resulting contacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from camera_tracking import audit, score as tracking
from rover_replay.records import canonical, digest, seal
from single_survey import driving_score as reference

from . import drive as D


def check_input(recipe, row, x):
    c, opt = D.sim.course(recipe["seed"], recipe["part"], row["index"])
    origin, pair = D.parked(c, opt)
    if not np.array_equal(x["pair"], pair) or not np.array_equal(x["origin"], origin):
        raise ValueError("camera departure render")
    if 0 in opt.lost and (
        x["support"].any() or x["raised"].any() or x["disparity"].any()
    ):
        raise ValueError("missing initial stereo frame")


def comparison():
    # Retain each predeclared comparison even when the models chosen on
    # development differ across pilot and full runs.
    pairs = tuple((arm, "tuned") for arm in D.ARMS if arm != "tuned")
    additional = (
        ("agreement", "depth"),
        ("agreement", "reduced"),
        ("depth", "frozen"),
        ("depth", "reduced"),
        ("tuned", "single"),
    )
    return reference.Comparison(
        D.ARMS, pairs + additional, D.store, "pair", check_input
    )


def run(
    folder,
    previous,
    root,
    out,
    *,
    pilot=False,
    portable=False,
    verify=False,
    progress=None,
):
    survey = D.Survey.open(folder, previous, pilot)
    parts = {
        k: reference.analyze(
            root, k, survey, not portable, progress, comparison=comparison()
        )
        for k in D.PARTS
    }
    modules = (D, reference, audit, tracking)
    doc = dict(
        format="stereo-height-drives-1",
        scope="synthetic",
        pilot=pilot,
        selection=survey.key,
        prior=survey.prior_key,
        primary=["combined", survey.selected, "tuned"],
        parts=parts,
        scoring=digest(Path(__file__).read_bytes()),
        code={m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules},
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed stereo driving study")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "root", "out"):
        p.add_argument(name, type=Path)
    for flag in ("pilot", "portable", "verify"):
        p.add_argument("--" + flag, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
