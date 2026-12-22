"""Replay a closed synthetic perception, grasp, placement and verification trial.

The fixture recipe is maintained separately from the two-camera observer.
The observer has no access to labels, the contact trajectory or the answer key.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.manip_exchange import inspect
from rover_replay.records import Profile, canonical, digest, natural, parse, seal
from .barriers import CASES, layout, physical
from .clearance import check, cloud
from .contact import DESTINATION, locate
from .guard_trial import simulate
from .head_data import LOOKS, HELD_TOOLS, TRAIN_TOOLS
from .pair_review import encoded_fixture, evaluate
from .placement import search
from .scene import DISTORTIONS, sequence, calibration, make

SCHEMA = "virtual-transfer-review-v1"
LABELS = ("pick", *TRAIN_TOOLS, *HELD_TOOLS)


def _encode(obj):
    return canonical(obj) + b"\n"


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32_000_000:
        raise ValueError("unexpected review file")
    return path.read_bytes()


def _recipe(recipe):
    if type(recipe) is not dict or set(recipe) != {"label", "seed", "style", "case"}:
        raise ValueError("trial recipe")
    natural(recipe["seed"], 1, 2**31)
    if (
        recipe["case"] not in CASES
        or recipe["style"] not in DISTORTIONS
        or recipe["label"] not in LABELS
    ):
        raise ValueError("trial scenario")
    return (
        recipe["seed"],
        recipe["style"],
        recipe["label"],
        layout(recipe["seed"], recipe["case"]),
    )


def _observe(folder, head, surface):
    """Only the saved capture and frozen models are visible to this step."""
    result, pair, choice = evaluate(folder, head, surface, swept=True)
    if result["source"] != "synthetic":
        raise ValueError("simulation only")
    landing = None
    if choice.pick:
        points = cloud(pair)
        clearance = check(points, choice.pick.chosen)
        if clearance.outcome != "clear":
            raise ValueError("corridor mismatch")
        landing = search(points, choice.pick, DESTINATION, rotate=True)
        result["corridor"] = asdict(clearance)
        result["landing"] = asdict(landing)
    return result, choice.pick, landing


def _score(recipe, pick, landing, profile):
    seed, style, label, bars = _recipe(recipe)
    extra = {}
    score = dict(
        target=label == "pick",
        selected=pick is not None,
        visible=None,
        verified=False,
        dynamics_run=False,
    )
    if pick is None:
        score["outcome"] = "abstained" if score["target"] else "correct_rejection"
    elif not score["target"]:
        # Count any negative proposal before attempting to use the planner.
        score["outcome"] = "wrong_tool"
    else:
        i = pick.chosen.index
        _, mask = sequence(
            seed, label, style, look=LOOKS[i], sample=1 + i * 8, count=1, barriers=bars
        )
        score["visible"] = mask.hit(pick.chosen.pixel)
        if not landing.allowed:
            score["outcome"] = "landing_blocked"
            return score, extra
        truth = make(seed, label, style)[1]
        center, yaw = locate(calibration(seed, style), truth.center, truth.axis)
        sim = simulate(
            seed,
            style,
            truth,
            pick,
            blocks=physical(center, yaw, bars),
            adjust=landing.offset_m,
            turn=landing.turn_rad,
            effort_n=9.2,
            detail=True,
        )
        extra["transfer.json"] = _encode(sim)
        score.update(
            outcome=sim["outcome"], dynamics_run="inputs" in sim, reason=sim["reason"]
        )
        if sim.get("inputs"):
            result = inspect(sim, profile)
            extra["action.json"] = _encode(result)
            score["outcome"] = result["phase"]
            score["reason"] = result["reason"]
            if not score["visible"]:
                score["outcome"] = "off_strip"
            score["verified"] = score["outcome"] == "verified"
    return score, extra


def replay(folder, head, surface, *, recipe=None):
    """With a recipe record a trial. Otherwise re-execute and compare without writing."""
    write = recipe is not None
    if folder.is_symlink():
        raise ValueError("unexpected directory")
    if write:
        _recipe(recipe)
        folder.mkdir(parents=True, exist_ok=False)
    else:
        recipe = parse(_read(folder / "recipe.json"))
    seed, style, label, bars = _recipe(recipe)
    info, raw = encoded_fixture(seed, style, label, False, barriers=bars)
    files = {
        "recipe.json": _encode(recipe),
        "capture.json": _encode(info),
        "frames.npz": raw,
    }

    def match(name, data):
        path = folder / name
        if write:
            seal(path, data)
        elif _read(path) != data:
            raise ValueError("replay diverged at " + name)

    # Bind the raw exposure arrays before allowing any simulated consequence.
    for name, data in files.items():
        match(name, data)
    obs, pick, landing = _observe(folder, head, surface)
    files["observation.json"] = _encode(obs)
    match("observation.json", files["observation.json"])
    profile = Profile.read()
    score, extra = _score(recipe, pick, landing, profile)
    for name, data in extra.items():
        match(name, data)
    files.update(extra)
    manifest = dict(
        schema=SCHEMA,
        scope="synthetic-only",
        approval=False,
        profile_sha256=profile.sha256,
        versions=dict(numpy=np.__version__, opencv=cv.__version__),
        effort_n=9.2,
        receiver="surveyed-empty-beyond-source-table",
        score=score,
        files={k: digest(v) for k, v in files.items()},
    )
    if score["dynamics_run"]:
        import mujoco

        manifest["versions"]["mujoco"] = mujoco.__version__
    match("review.json", _encode(manifest))
    if {p.name for p in folder.iterdir()} != set(files) | {"review.json"}:
        raise ValueError("unexpected trial artifact")
    return manifest


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("record")
    verify = sub.add_parser("verify")
    for cmd in (demo, verify):
        for name in ("folder", "head", "surface"):
            cmd.add_argument(name, type=Path)
    demo.add_argument("--label", choices=LABELS, default="pick")
    demo.add_argument("--seed", type=int, default=38134003)
    demo.add_argument("--case", choices=CASES, default="near")
    demo.add_argument("--style", choices=DISTORTIONS, default="glare")
    a = p.parse_args()
    recipe = (
        dict(seed=a.seed, style=a.style, label=a.label, case=a.case)
        if a.command == "record"
        else None
    )
    result = replay(a.folder, a.head, a.surface, recipe=recipe)
    print(canonical(result["score"]).decode())


if __name__ == "__main__":
    main()
