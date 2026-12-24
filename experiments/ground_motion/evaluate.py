"""Lock the checkpoint choice and estimate coverage before the paired test."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import math

import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from visual_motion import evaluate as reference
from wheel_localization import signals as S

from . import inputs as I, generate as G, corpus as C, model as M


def estimate(data, models):
    views = {k: data.view(k) for k in I.MODES}
    pair = views["dual"]
    mono = views["mono"]
    allowed = pair.mask
    if not np.array_equal(mono.choices, pair.choices[:, :, :2]) or not np.array_equal(
        mono.mask, pair.mask[:, :, :2]
    ):
        raise ValueError("different left camera measurements")
    v = pair.choices
    base = v[..., 0, :]
    values = {"local": base}
    for j, k in enumerate(("ground", "stereo"), 1):
        values[k] = np.where(allowed[..., j, None], v[..., j, :], base)
    scales = {}
    weights = {}
    for k, b in views.items():
        y = models[k](b)
        values[k] = y.velocity
        absent = ~b.mask[..., 1:].any(-1)
        if (
            not np.array_equal(y.velocity[absent], base[absent])
            or y.weights[~b.mask].any()
            or (y.weights < 0).any()
            or not np.allclose(y.weights.sum(-2), 1.0, rtol=0, atol=1e-6)
            or not np.allclose(y.scale[absent], b.scale[absent], rtol=0, atol=0)
        ):
            raise ValueError("missing evidence altered local result")
        scales[k] = S.DT * y.scale.astype(float).sum(-1)
        weights[k] = y.weights.astype(float).mean((0, 1)).tolist()
    return values, scales, weights, pair


def strata(data, batch, mode):
    if mode not in I.MODES:
        raise ValueError("unknown model")
    ground = data.raw["ground"]
    used = ground[..., 0]
    mean = ground[..., 18].sum(-1) / np.maximum(used.sum(-1), 1.0)
    missing = ~batch.mask[..., 1 : M.sources(mode)].any(-1)
    return np.where(
        missing.mean(-1) >= 0.1, "loss", np.where(mean > 0.55, "coherent", "other")
    )


def compare(data, models):
    values, scales, weights, pair = estimate(data, models)
    valid = pair.mask[..., 1:]
    metrics = {}
    ends = {}
    for name, velocity in values.items():
        path = S.integrate(velocity, pair.omega)
        error = np.linalg.norm(path[..., :2] - data.truth[..., :2], axis=-1)
        e = error[:, -1]
        ends[name] = e
        item = dict(
            endpoint=reference.stats(e),
            over80=int((e > 0.08).sum()),
            over200=int((e > 0.2).sum()),
            path=reference.stats(error.mean(-1)),
            worst=int(e.argmax()),
            criterion=float(e.mean() + 0.25 * np.percentile(e, 95)),
        )
        if name in weights:
            item["mean_weights"] = weights[name]
        metrics[name] = item
    report = dict(
        drives=len(data.truth),
        appearances=dict(Counter(data.conditions)),
        intervals=int(np.prod(valid.shape[:2])),
        ground_absent=int((~valid[..., 0]).sum()),
        stereo_absent=int((~valid[..., 1]).sum()),
        both_absent=int((~valid.any(-1)).sum()),
        methods=metrics,
    )
    return (
        report,
        ends,
        {k: (ends[k], scales[k], strata(data, pair, k)) for k in I.MODES},
    )


def threshold(x):
    n = len(x)
    rank = math.ceil(0.95 * (n + 1))
    if x.ndim != 1 or not np.isfinite(x).all() or (x < 0.0).any():
        raise ValueError("non-finite calibration")
    return dict(n=n, rank=rank, cut=float(np.sort(x)[rank - 1]) if rank <= n else None)


def fit(data):
    error, scale, group = data
    if (
        not np.isfinite(scale).all()
        or np.min(scale) <= 0
        or error.shape != scale.shape
        or group.shape != scale.shape
    ):
        raise ValueError("invalid scale for calibration")
    ratio = error / scale
    bins = ("loss", "coherent", "other")
    if not np.isin(group, bins).all():
        raise ValueError("unknown calibration stratum")
    return dict(
        fixed=threshold(error),
        pooled=threshold(ratio),
        bins={k: threshold(ratio[group == k]) for k in bins},
    )


def coverage(cal, data):
    e, scale, group = data

    def number(x):
        return np.inf if x["cut"] is None else x["cut"]

    def counts(radii):
        ok = np.isfinite(radii)
        narrow = radii <= 0.08
        return dict(
            covered=int((ok & (e <= radii)).sum()),
            finite=int(ok.sum()),
            declined=int((~ok).sum()),
            narrow=int(narrow.sum()),
            narrow_miss=int(((e > 0.08) & narrow).sum()),
            width=reference.stats(radii[ok]) if ok.any() else None,
        )

    conditional = np.array([number(cal["bins"][k]) for k in group]) * scale
    return dict(
        strata=dict(Counter(group.tolist())),
        fixed=counts(np.full_like(scale, number(cal["fixed"]))),
        pooled=counts(number(cal["pooled"]) * scale),
        conditional=counts(conditional),
    )


def suite(archive, models, pilot):
    train = C.load(archive, G.TRAIN, pilot=pilot)
    dev = C.load(archive, ("dev",), pilot=pilot)
    C.separate(train, dev)
    inputs = {**train.keys, **dev.keys}
    estimators = {}
    for k in I.MODES:
        m = M.Model.load(models, k, inputs=inputs, pilot=pilot)
        doc = parse((models / k / "model.json").read_bytes())
        expected = {
            **C.code(),
            "model": digest(Path(M.__file__).read_bytes()),
            "fit": digest(Path(__file__).with_name("train.py").read_bytes()),
            "loss": digest(Path(reference.__file__).with_name("train.py").read_bytes()),
        }
        if expected != doc["code"]:
            raise ValueError("training sources changed")
        estimators[k] = m
    scores, _, _ = compare(dev, estimators)
    criteria = {k: v["criterion"] for k, v in scores["methods"].items()}
    for k in I.MODES:
        best = parse((models / k / "model.json").read_bytes())["best"]["objective"]
        if abs(criteria[k] - best) > 4e-6:
            raise ValueError("changed development objective")
    selected = min(I.MODES, key=criteria.get)
    raw = (
        canonical(
            dict(
                format="ground-choice-1",
                scope="synthetic",
                pilot=pilot,
                code=digest(Path(__file__).read_bytes()),
                scores=scores,
                chosen=selected,
                best_overall=min(criteria, key=criteria.get),
                inputs=inputs,
                models={k: m.key for k, m in estimators.items()},
            )
        )
        + b"\n"
    )
    return (train, dev), estimators, raw


def evaluate(archive, earlier, estimators, choice, pilot):
    cal = C.load(archive, ("calibration",), pilot=pilot)
    cuts = {k: fit(v) for k, v in compare(cal, estimators)[2].items()}
    separate = [*earlier, cal]
    sources = cal.keys.copy()
    response = {}
    shared = None
    pairs = (
        ("ground", "stereo"),
        ("ground", "local"),
        ("mono", "ground"),
        ("mono", "stereo"),
        ("dual", "stereo"),
        ("dual", "ground"),
        ("dual", "mono"),
    )
    for name in G.EVAL:
        sample = C.load(archive, (name,), pilot=pilot)
        sources.update(sample.keys)
        if name in G.OTHER:
            C.same(sample, shared)
        else:
            separate.append(sample)
        if name == "compound":
            shared = sample
        report, ends, uncertainty = compare(sample, estimators)
        report["differences"] = {
            a + "_minus_" + b: reference.paired(ends[a], ends[b]) for a, b in pairs
        }
        report["calibration"] = {
            k: coverage(cuts[k], v) for k, v in uncertainty.items()
        }
        response[name] = report
        print(name, flush=True)
    C.separate(*separate)
    return (
        canonical(
            dict(
                format="ground-test-1",
                scope="synthetic",
                pilot=pilot,
                chosen=parse(choice)["chosen"],
                selection=digest(choice),
                inputs=sources,
                calibration=cuts,
                primary=["bands", "ground_minus_stereo"],
                results=response,
            )
        )
        + b"\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "models", "choice"):
        p.add_argument(k, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data, models, raw = suite(a.archive, a.models, a.pilot)
    if a.verify or a.score:
        if raw != a.choice.read_bytes():
            raise ValueError("different checkpoint choice")
    else:
        seal(a.choice, raw)
    print(parse(raw)["chosen"], digest(raw), flush=True)
    if a.score:
        value = evaluate(a.archive, data, models, raw, a.pilot)
        if a.verify:
            if a.score.read_bytes() != value:
                raise ValueError("different score")
        else:
            seal(a.score, value)
        print(digest(value))


if __name__ == "__main__":
    main()
