"""Calibrate simultaneous error bands and evaluate separately on new courses."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, parse, seal, digest
from rover_dynamics.motion import integrate
from . import capture as A, features as F, model as M, data as D, bands as B

BASELINES = ("recurrent", "identified", "decay")


def deviations(net, batch):
    q = net.condition(batch.past).apply(batch.proposal, batch.baseline)
    error = np.linalg.norm(q.path[..., :2] - batch.target[..., :2], axis=-1)
    return error, q.scale.astype(float)


def predict(net, rows):
    values = [deviations(net, b) for b in rows.windows()]
    return tuple(np.concatenate(v, 0) for v in zip(*values, strict=True))


def code():
    return {
        **A.code(),
        **{m.__name__: digest(Path(m.__file__).read_bytes()) for m in (M, D, B)},
        "evaluation": digest(Path(__file__).read_bytes()),
        "train": digest(Path(__file__).with_name("train.py").read_bytes()),
    }


def select(inputs, models, pilot):
    d = D.training(inputs, pilot=pilot)
    candidates = {}
    best = {}
    nets = {}
    for kind in F.TYPES:
        nets[kind] = {}
        values = {}
        for seed in F.SEEDS:
            net = M.Model.load(models, kind, seed, pilot=pilot, keys=d.keys)
            doc = parse((models / kind / str(seed) / "model.json").read_bytes())
            if (
                doc["code"]
                != {
                    **A.code(),
                    "model": digest(Path(M.__file__).read_bytes()),
                    "train": code()["train"],
                    "data": digest(Path(D.__file__).read_bytes()),
                }
                or doc["training_queries"] != len(d.train)
                or doc["development_queries"] != len(d.dev)
            ):
                raise ValueError("different training conditions")
            errors, _ = predict(net, d.dev)
            metric = d.metric(errors)
            if abs(metric["metric"] - doc["best"]["metric"]) > 2e-6:
                raise ValueError("changed validation score")
            values[str(seed)] = dict(
                **metric, model=net.key, epoch=doc["best"]["epoch"]
            )
            nets[kind][seed] = net
        best[kind] = min(F.SEEDS, key=lambda x: values[str(x)]["metric"])
        candidates[kind] = values
    return nets, dict(chosen=best, candidates=candidates, inputs=d.keys), d.drives


def fields(net, panel):
    x = D.grouped(panel)
    shape = (len(panel), A.N, 20)
    if isinstance(net, str):
        if net == "decay":
            y = F.correct(x.baseline, F.decay(x.past, 20))
        elif net in ("recurrent", "identified"):
            y = x.baseline if net == "recurrent" else x.identified
        else:
            raise ValueError("unknown baseline")
        e = np.linalg.norm(integrate(y)[..., :2] - x.target[..., :2], axis=-1)
        return e.reshape(shape), None
    errors, scale = predict(net, x)
    return errors.reshape(shape), scale.reshape(shape)


def combine(net, panels):
    output = [fields(net, q) for q in panels]
    e, s = zip(*output, strict=True)
    return np.stack(e, axis=1), None if s[0] is None else np.stack(s, axis=1)


def groups(errors, scale):
    if len(errors) % 2:
        raise ValueError("unpaired sampling groups")
    return tuple(zip(np.split(errors, 2), np.split(scale, 2), strict=True))


def calibration(inputs, models, *, pilot):
    nets, spec, seen = select(inputs, models, pilot)
    panels = [A.read(inputs, k, pilot=pilot) for k in A.CAL]
    A.match(panels)
    if set(seen) & set(panels[0].drives):
        raise ValueError("calibration drive reused")
    cuts = {}
    for kind, seed in spec["chosen"].items():
        errors, scale = combine(nets[kind][seed], panels)
        cuts[kind] = dict(
            estimated=B.cutoff(groups(errors, scale)),
            fixed=B.cutoff(groups(errors, B.constant(errors))),
        )
        if not pilot and None in cuts[kind].values():
            raise ValueError("not enough independent drives")
    doc = dict(
        format="progress-selection-1",
        scope="synthetic",
        pilot=pilot,
        source=code(),
        **spec,
        calibration=D.keys(panels),
        count_per_group=len(panels[0]) // 2,
        cuts=cuts,
    )
    return doc, nets, (*seen, *panels[0].drives)


def report(panels, nets, spec):
    estimates = {k: combine(k, panels)[0] for k in BASELINES}
    by_seed = {}
    calibrated = {}
    for kind in F.TYPES:
        chosen = spec["chosen"][kind]
        rows = []
        by_seed[kind] = {}
        for seed in F.SEEDS:
            e, s = combine(nets[kind][seed], panels)
            by_seed[kind][str(seed)] = B.summary(e)
            rows.append(e)
            if seed == chosen:
                t = spec["cuts"][kind]
                calibrated[kind] = dict(
                    seed=seed,
                    score=B.summary(e),
                    estimated=B.coverage(e, s, t["estimated"]),
                    fixed=B.coverage(e, B.constant(e), t["fixed"]),
                )
        # Average errors, not forecasts. This measures initialization sensitivity,
        # without paying for or attributing a gain to a runtime ensemble.
        estimates[kind] = np.mean(rows, axis=0)
    contrasts = (
        ("persistence", "recurrent"),
        ("persistence", "identified"),
        ("persistence", "decay"),
        ("persistence", "direct"),
        ("ground", "persistence"),
        ("ground", "recurrent"),
    )
    return dict(
        methods={k: B.summary(e) for k, e in estimates.items()},
        seeds=by_seed,
        calibrated=calibrated,
        contrasts={
            a + "_minus_" + b: B.comparison(estimates[a], estimates[b])
            for a, b in contrasts
        },
    )


def merged(items):
    A.separate(*items)
    return A.Panel(
        {k: np.concatenate([p.arrays[k] for p in items]) for k in items[0].arrays},
        tuple(k for p in items for k in p.drives),
        tuple(k for p in items for k in p.photos),
        {k: v for p in items for k, v in p.inputs.items()},
        D.keys(items),
    )


def evaluate(folder, spec, nets, seen):
    pilot = spec["pilot"]
    other = A.read(folder, "ordinary", pilot=pilot)
    used = set(seen)
    if used & set(other.drives):
        raise ValueError("reused generalization drive")
    used.update(other.drives)
    subjects = []
    panels = []
    for part in A.R.S.TEST:
        observations = [
            A.read(folder, part + "-" + s, pilot=pilot)
            for s in (*A.R.VIEWS, *A.R.EXTRA)
        ]
        A.match(observations)
        if used & set(observations[0].drives):
            raise ValueError("reused confirmation drive")
        used.update(observations[0].drives)
        if len(observations[0]) != 2 * spec["count_per_group"]:
            raise ValueError("different draw count")
        subjects.extend(observations)
        panels.append(observations)
    out = dict(ordinary=report([other], nets, spec))
    n = spec["count_per_group"]
    for tag, s in (("random", slice(0, n)), ("selected", slice(n, 2 * n))):
        v = [merged([p.take(s) for p in pair]) for pair in zip(*panels, strict=True)]
        A.match(v)
        out[tag] = report(v[: len(A.R.VIEWS)], nets, spec)
        for k, panel in zip(A.R.EXTRA, v[len(A.R.VIEWS) :], strict=True):
            out[tag + "-" + k] = report([panel], nets, spec)
    return dict(
        format="progress-results-1",
        scope="synthetic",
        pilot=pilot,
        selection=digest(canonical(spec) + b"\n"),
        inputs=D.keys([other, *subjects]),
        resamples=B.SAMPLES,
        groups=out,
        source=code(),
        primary=out["selected"]["contrasts"]["persistence_minus_recurrent"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for tag in ("inputs", "models", "selection"):
        p.add_argument(tag, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    spec, nets, seen = calibration(a.inputs, a.models, pilot=a.pilot)
    raw = canonical(spec) + b"\n"
    if a.score or a.verify:
        if a.selection.read_bytes() != raw:
            raise ValueError("different calibration")
    else:
        seal(a.selection, raw)
    print(digest(raw), spec["chosen"], spec["cuts"], flush=True)
    if a.score:
        result = evaluate(a.inputs, spec, nets, seen)
        raw = canonical(result) + b"\n"
        if a.verify:
            if raw != a.score.read_bytes():
                raise ValueError("different motion comparison")
        else:
            seal(a.score, raw)
        print(digest(raw), result["primary"])


if __name__ == "__main__":
    main()
