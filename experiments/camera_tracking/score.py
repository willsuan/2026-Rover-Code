"""Independently score the actuator traces, contact samples and observed poses."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from corridor_study import choice, score as fixed
from rover_dynamics.scores import describe, wrapped, paired
from rover_replay.records import canonical, digest, seal, natural
from study_io import driving
from trajectory_study.route import INTERVALS, MOVING, MAX_SPEED
from visual_motion import scene
from wheel_localization import signals
from . import archive as A, simulate as S, policy as Q

AT = np.arange(0, MOVING, INTERVALS)
TIMES = AT * S.BLOCK
PHOTOS = ("restored", "bands", "soft")


def recover(x, origin):
    """Integrate each completed velocity interval in its middle heading."""
    v = x["motion"][None]
    path = signals.integrate(v[:, :, :2], v[:, :, 2])[0]
    path[:, :2] = signals.rotate(path[:, :2], origin[2])
    return np.vstack((origin, path + origin))


def feedback(c, method, entry, x):
    record = entry["summary"]
    stop = record["first_hold"]
    count = natural(record["original"]["decisions"], 0, len(AT))
    expected = len(AT) if stop is None else int((TIMES < stop).sum())
    measured = x["feedback"]
    if count != expected or measured[count:].any():
        raise ValueError("decision times disagree")
    origin = x["poses"][0] + c.poses[0]
    truth = x["poses"][TIMES]
    estimated = recover(x, origin)
    requested = truth + c.poses if method == "fix" else estimated[AT]
    error = requested[:count] - measured[:count]
    error[:, 2] = wrapped(error[:, 2])
    if np.max(abs(error), initial=0) > 1.0e-7:
        raise ValueError("received a different tracking pose")
    if not count:
        return None
    d = measured[:count] - truth[:count]
    dist = np.linalg.norm(d[:, :2], axis=-1)
    return dict(
        mean_m=float(dist.mean()),
        last_m=float(dist[-1]),
        peak_m=float(dist.max()),
        heading_rad=abs(float(wrapped(d[-1, 2]))),
        missing=int((~x["images"][: AT[count - 1], :, 0].astype(bool).any(1)).sum()),
    )


def arrival(recipe, method, row, x, settings):
    i = row["index"]
    seed = recipe["seed"]
    c, opt = S.course(seed, recipe["part"], i)
    if (
        row["reference"] != asdict(c.route)
        or set(row["arms"]) != {method}
        or row["perturbations"] != scene.identify(S.noise(seed, i))
        or row["optics"] != asdict(opt.exposure)
        or row["lost"] != list(opt.lost)
    ):
        raise ValueError("unmatched study condition")
    entry = row["arms"][method]
    summary = entry["summary"]
    if method not in Q.OPTICAL or summary["declined"]:
        if (
            x["images"].any()
            or x["quality"].any()
            or row["views"] != scene.identify([])
        ):
            raise ValueError("hidden camera observations")
    else:
        if row["views"] == scene.identify([]):
            raise ValueError("missing camera source")
        for t in opt.lost:
            if any(x[k][max(0, t - 1) : t + 1].any() for k in ("images", "quality")):
                raise ValueError("an image crossed an outage")
    values = fixed.recompute(entry, x, c.route, settings)
    values["limit_s"] = float(
        0.02 * np.sum(np.max(abs(x["commands"]), axis=1) >= MAX_SPEED - 1e-6)
    )
    diag = feedback(c, method, entry, x)
    if (diag is None) != values["declined"]:
        raise ValueError("no action opportunities after departure")
    origin = canonical(
        [
            row["first"],
            row["reference"],
            row["perturbations"],
            summary["declined"],
            summary["knots_m"],
            summary["raised_cells"],
            summary["clearance_m"],
            summary["coverage"],
            scene.identify([x["poses"][0], x["intended"], x["up"], x["gyro"][0]]),
        ]
    )
    return values, diag, digest(origin)


def counts(a, b):
    return dict(
        added=np.flatnonzero(a & ~b).tolist(), removed=np.flatnonzero(b & ~a).tolist()
    )


def summarize(results, errors):
    arrays = {
        k: {m: np.asarray([row[m] for row in v]) for m in v[0]}
        for k, v in results.items()
    }
    data = driving.report(arrays, "learned")
    for k, rows in errors.items():
        data["arms"][k]["belief"] = describe(
            {m: np.asarray([x[m] for x in rows]) for m in rows[0]}
        )
        data["arms"][k]["contacts"] = np.flatnonzero(arrays[k]["strike"]).tolist()
    metrics = ("success", "strike", "unsettled", "variation_mps", "tracking_m")
    comparisons = (
        ("camera", "local"),
        ("identified", "fixed"),
        ("identified", "camera"),
        ("fixed", "camera"),
        ("learned", "camera"),
        ("learned", "identified"),
        ("learned", "blind"),
    )
    extra = {}
    for a, b in comparisons:

        def values(k):
            return {m: arrays[k][m] for m in metrics}

        extra[a + "_vs_" + b] = dict(
            arrivals=counts(arrays[a]["success"], arrays[b]["success"]),
            impacts=counts(arrays[a]["strike"], arrays[b]["strike"]),
            **paired(values(a), values(b)),
        )
    data["changes"] = extra
    return data


def run(root, *, pilot=False):
    shared = None
    models = None
    inputs = {}
    reference = {}
    outcomes = {}
    for part in S.SIZES:
        inputs[part] = {}
        results = {k: [] for k in Q.ARMS}
        errors = {k: [] for k in Q.ARMS}
        departure = {}
        for k in Q.ARMS:
            repo = A.source(root, part, k, pilot=pilot)
            recipe = repo.recipe
            settings = choice.Settings(**recipe["settings"])
            expected = [
                recipe[x]
                for x in ("seed", "camera", "local", "settings", "code", "versions")
            ]
            if shared is None:
                shared = expected
            if expected != shared:
                raise ValueError("different project versions")
            if k in Q.NEURAL:
                if models is None:
                    models = recipe["response"]
                if models != recipe["response"]:
                    raise ValueError("different responses")
            inputs[part][k] = repo.inventory()[1]
            for row, raw in repo.read():
                i = row["index"]
                x = {name: v[0] for name, v in raw.items()}
                values, belief, origin = arrival(recipe, k, row, x, settings)
                if departure.setdefault(i, origin) != origin:
                    raise ValueError("different starting evidence")
                key = (k, i)
                state = (origin, row["arms"][k]["fingerprint"])
                if part == "combined":
                    reference[key] = state
                elif part in PHOTOS:
                    if origin != reference[key][0] or (
                        k not in Q.OPTICAL and reference[key] != state
                    ):
                        raise ValueError("appearance affected a nonvisual input")
                results[k].append(values)
                if belief is not None:
                    errors[k].append(belief)
        outcomes[part] = summarize(results, errors)
        print(part, flush=True)
    return dict(
        format="camera-tracking-score-1",
        scope="synthetic",
        pilot=pilot,
        sources=inputs,
        code=digest(Path(__file__).read_bytes()),
        primary=["combined", "learned", "identified"],
        response=models,
        results=outcomes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    raw = canonical(run(a.root, pilot=a.pilot)) + b"\n"
    if a.verify:
        if raw != a.out.read_bytes():
            raise ValueError("different tracking score")
    else:
        seal(a.out, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
