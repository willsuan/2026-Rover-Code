"""Reconstruct the controller's feedback and score all paired mechanical traces."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from corridor_study import choice, score as fixed
from progress_study import flights
from rover_dynamics.episodes import BLOCK
from rover_dynamics.scores import wrapped, distribution
from rover_replay.records import canonical, digest, seal
from rover_replay.local_motion import PROFILE
from study_io import driving
from trajectory_study.route import MOVING, INTERVALS, LENGTH
from wheel_localization import model, signals as S, export

from . import observer as O, archive as A, simulate as F

AT = np.arange(0, MOVING, INTERVALS)
END = AT * BLOCK


def infer(config, evidence, initial, net):
    x = S.Evidence.select(evidence[None], config.layout)
    if config.method == "mixed":
        result = net(x)
        out = result.track(x)
    else:
        out = S.integrate(S.baseline(x, median=config.method == "median"), x.omega)
    path = np.concatenate([np.zeros((1, 3)), out[0]])
    path[:, :2] = S.rotate(path[:, :2], initial[2])
    return path + initial


def inspect(c, key, entry, trace, net):
    law = entry["summary"]
    n = law["original"]["decisions"]
    stop = law["first_hold"]
    expected = len(AT) if stop is None else int((END < stop).sum())
    got = trace["feedback"]
    if type(n) is not int or n != expected or got[n:].any():
        raise ValueError("wrong decision opportunities")
    u = trace["commands"].reshape(LENGTH, BLOCK, 2).mean(1).astype(np.float32)
    observed = trace["evidence"]
    if not np.array_equal(u, observed[:, :2]):
        raise ValueError("motion observer did not use applied commands")
    pose = trace["poses"]
    truth = pose[END]
    origin = pose[0] + c.poses[0]
    cfg = O.ARMS[key]
    prediction = None
    if cfg is None:
        want = truth + c.poses
    else:
        prediction = infer(cfg, observed, origin, net)
        want = prediction[AT]
    residual = got[:n] - want[:n]
    residual[:, 2] = wrapped(residual[:, 2])
    if np.max(abs(residual), initial=0) > 2e-5:
        raise ValueError("observed pose does not match the rate history")
    err = got[:n] - truth[:n]
    if not len(err):
        return None
    distance = np.linalg.norm(err[:, :2], axis=1)
    out = dict(
        mean_m=float(distance.mean()),
        last_m=float(distance[-1]),
        peak_m=float(distance.max()),
        last_rad=abs(float(wrapped(err[-1, 2]))),
    )
    if prediction is not None:
        out["drift_m"] = float(np.linalg.norm(prediction[-1, :2] - pose[-1, :2]))
        out["drift_rad"] = float(abs(wrapped(prediction[-1, 2] - pose[-1, 2])))
    return out


def collect(store, net):
    spec = store.recipe
    settings = choice.Settings(**spec["settings"])
    result = {k: [] for k in O.ARMS}
    errors = {k: [] for k in O.ARMS}
    for row, raw in store.read():
        course = flights.course(spec["seed"], spec["part"], row["index"])
        if row["reference"] != asdict(course.route) or set(row["arms"]) != set(O.ARMS):
            raise ValueError("unequal courses")
        for j, k in enumerate(O.ARMS):
            entry = row["arms"][k]
            trace = {name: v[j] for name, v in raw.items()}
            record = fixed.recompute(entry, trace, course.route, settings)
            record["limit_s"] = float(
                0.02 * np.sum(np.max(abs(trace["commands"]), axis=1) >= 0.95 - 1e-6)
            )
            result[k].append(record)
            e = inspect(course, k, entry, trace, net)
            if (e is None) != record["declined"]:
                raise ValueError("missing observer estimates")
            if e is not None:
                errors[k].append(e)
    measures = {
        k: {name: np.array([r[name] for r in rows]) for name in rows[0]}
        for k, rows in result.items()
    }
    report = driving.report(measures, "mixed")
    for k, rows in errors.items():
        metrics = {
            name: distribution(np.asarray([r[name] for r in rows])) for name in rows[0]
        }
        report["arms"][k]["estimation"] = metrics
    report["no_encoders"] = driving.report(
        {k: measures[k] for k in ("commands", "queue", "fix")}, "commands"
    )
    report["no_encoders"]["eligible_stack"] = spec["family"] == "simple"
    return report


def evaluate(root, models, pilot=False, progress=None):
    net = model.Model.load(models, "mixed")
    if digest(export.package(net)) != PROFILE:
        raise ValueError("motion model does not match the embedded reader")
    sources = {}
    reports = {}
    settings = None
    for family in F.FAMILIES:
        reports[family] = {}
        sources[family] = {}
        for part in A.SIZES:
            store = A.source(root, family, part)
            r = store.recipe
            expected = (230499, 4) if pilot else (A.SEED, A.SIZES[part])
            if (r["seed"], r["groups"]) != expected:
                raise ValueError("unexpected seed or group count")
            common = [
                r[k] for k in ("models", "settings", "versions", "code", "profile")
            ]
            if settings is None:
                settings = common
            if common != settings:
                raise ValueError("different feedback settings")
            sources[family][part] = store.inventory()[1]
            reports[family][part] = collect(store, net)
            if progress:
                progress(family, part)
    code = {
        p.name: digest(p.read_bytes())
        for p in (Path(__file__), Path(model.__file__), Path(export.__file__))
    }
    return dict(
        scope="synthetic",
        format="feedback-score-1",
        pilot=pilot,
        sources=sources,
        code=code,
        results=reports,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "models", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    score = evaluate(a.root, a.models, a.pilot, lambda x, y: print(x, y, flush=True))
    data = canonical(score) + b"\n"
    if a.verify:
        if a.report.read_bytes() != data:
            raise ValueError("changed feedback score")
    else:
        seal(a.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
