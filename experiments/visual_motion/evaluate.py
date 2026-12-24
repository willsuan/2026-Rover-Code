"""Separate development selection, empirical calibration and paired test scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import argparse
import math

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from wheel_localization import signals as S, model as W
from . import archive as A, cohort as T, evidence as E, fusion as F, scene as C

RESAMPLES = 4000


@dataclass(frozen=True)
class Suite:
    local: W.Model
    models: dict

    @classmethod
    def load(cls, prior, weights, sources, *, pilot=False):
        local = W.Model.load(prior, "mixed")
        code = T.code()
        code["train"] = digest(Path(__file__).with_name("train.py").read_bytes())
        gates = {}
        for name in F.TRAINED:
            gates[name] = F.Model.load(
                weights, name, local.key, pilot=pilot, sources=sources
            )
            if parse((weights / name / "fit.json").read_bytes())["code"] != code:
                raise ValueError("fit code changed")
        return cls(local, gates)

    def predictions(self, b, view):
        for k in F.METHODS:
            if k in self.models:
                yield k, self.models[k](b)
            else:
                yield k, F.geometry(k, b, view)

    @property
    def keys(self):
        return dict(local=self.local.key, **{k: v.key for k, v in self.models.items()})


def stats(values):
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid observations")
    out = np.percentile(values, [50, 95, 99, 100])
    return dict(
        n=len(values),
        mean=float(values.mean()),
        median=float(out[0]),
        p95=float(out[1]),
        p99=float(out[2]),
        maximum=float(out[3]),
    )


def paired(candidate, other):
    if candidate.ndim != 1 or candidate.shape != other.shape or not len(candidate):
        raise ValueError("paired estimates")
    d = candidate - other
    ids = np.random.default_rng(46081).integers(len(d), size=(RESAMPLES, len(d)))
    interval = np.quantile(d[ids].mean(axis=1), [0.025, 0.975])
    return dict(
        mean=float(d.mean()),
        interval95=interval.tolist(),
        reduced=int((d < 0).sum()),
        increased=int((d > 0).sum()),
    )


def summarize(panel, mode, models):
    truth = panel.truth
    v = panel.view(mode)
    b = E.encode(v, models.local)
    missing = ~b.valid[..., 1:].any(axis=-1)
    n, t = missing.shape
    results = {}
    ends = {}
    shared = {}
    for k, pred in models.predictions(b, v):
        if k != "nominal" and not np.array_equal(
            pred.velocity[missing], b.local[missing]
        ):
            raise ValueError("missing image changed velocity")
        path = pred.track(b)
        position = np.linalg.norm(path[..., :2] - truth[..., :2], axis=-1)
        end = position[:, -1]
        ends[k] = end
        item = dict(
            end_m=stats(end),
            path_m=stats(position.mean(axis=-1)),
            peak_m=stats(position.max(axis=-1)),
            velocity_mps=stats(
                np.linalg.norm(pred.velocity - S.velocity(truth), axis=-1).mean(axis=-1)
            ),
            over_80mm=int((end > 0.08).sum()),
            over_200mm=int((end > 0.20).sum()),
            worst=int(end.argmax()),
        )
        if k in E.OPTICAL:
            item["missing"] = int((~b.valid[..., E.EXPERTS.index(k)]).sum())
        if pred.weights is not None:
            mask = ~b.valid
            w = pred.weights
            if (
                w.shape != (n, t, E.COUNT, 2)
                or w[mask].any()
                or (w < 0).any()
                or not np.allclose(w.sum(axis=-2), 1.0, atol=1.0e-6, rtol=0.0)
            ):
                raise ValueError("camera gate normalization")
            # Track low weight even when optical estimates were available.
            item["deferred_with_support"] = int(
                (((w[..., 0, :] > 0.95).all(axis=-1)) & ~missing).sum()
            )
            item["mean_weights"] = dict(
                zip(E.EXPERTS, w.astype(float).mean((0, 1)).tolist(), strict=True)
            )
        if k == F.PRIMARY:
            shared["scale_m"] = S.DT * pred.scale.astype(float).sum(axis=-1)
            shared["end_m"] = end
        results[k] = item

    return dict(
        intervals=n * t,
        absent=int(missing.sum()),
        methods=results,
        difference_m={
            k: paired(ends[F.PRIMARY], e) for k, e in ends.items() if k != F.PRIMARY
        },
    ), shared


def refusal_counts(rows):
    return {
        k: dict(sum((Counter(row["reasons"][k]) for row in rows), Counter()))
        for k in E.OPTICAL
    }


def calibrate(values, pilot):
    err, scale = values["end_m"], values["scale_m"]
    n = len(err)
    if n != (3 if pilot else 256) or scale.shape != err.shape or (scale <= 0).any():
        raise ValueError("uncertainty calibration")
    rank = math.ceil(0.95 * (n + 1))
    # Pilots test arithmetic only and are far too small for 95% coverage.
    if rank > n:
        if not pilot:
            raise ValueError("insufficient calibration")
        rank = n
    return dict(
        n=n,
        rank=rank,
        fixed_m=float(np.sort(err)[rank - 1]),
        factor=float(np.sort(err / scale)[rank - 1]),
    )


def coverage(cal, values):
    e = values["end_m"]
    radius = values["scale_m"] * cal["factor"]
    return dict(
        covered=int((e <= radius).sum()),
        fixed_covered=int((e <= cal["fixed_m"]).sum()),
        error_over_80mm_below_radius_80mm=int(((e > 0.08) & (radius <= 0.08)).sum()),
        narrow=int((radius <= 0.08).sum()),
        radius_m=stats(radius),
    )


def selection(root, prior, weights, *, pilot=False):
    train, dev, ids = T.training(root, pilot=pilot)
    models = Suite.load(prior, weights, ids, pilot=pilot)
    results = {m: summarize(dev, m, models)[0] for m in E.MODES}
    metrics = {
        k: x["end_m"]["mean"] + 0.25 * x["end_m"]["p95"]
        for k, x in results["none"]["methods"].items()
    }
    chosen = min(metrics, key=metrics.get)
    document = dict(
        format="stereo-choice-1",
        scope="synthetic-development",
        pilot=pilot,
        code=digest(Path(__file__).read_bytes()),
        inputs=ids,
        models=models.keys,
        chosen=chosen,
        objective_m=metrics,
        results=results,
    )
    return models, [train, dev], canonical(document) + b"\n"


def held_out(root, models, previous, selection_key, *, pilot=False):
    cal = T.load(root, ("calibration",), pilot=pilot)
    T.independent([*previous, cal])
    cuts = {m: calibrate(summarize(cal, m, models)[1], pilot) for m in E.MODES}
    independent = [*previous, cal]
    panels = {}
    sources = dict(cal.identities)
    reference = None
    commands = None
    for name in C.EVAL:
        panel = T.load(root, (name,), pilot=pilot)
        if name in C.EXTRA:
            if reference is None:
                raise ValueError("missing mechanical reference")
            A.paired(reference.as_archive(), panel.as_archive())
        elif name == "test":
            independent.append(panel)
        else:
            # The five mechanical conditions deliberately reuse command seeds.
            # A change in a step can leave dynamics identical if it was missed.
            T.independent([*independent, panel])
            u = panel.measurements["raw"][..., :2]
            if commands is None:
                commands = u
            elif not np.array_equal(u, commands):
                raise ValueError("unpaired mechanical actions")
        if name == "compound":
            reference = panel
        sources.update(panel.identities)
        results = {}
        for mode in E.MODES:
            summary, values = summarize(panel, mode, models)
            summary["calibration"] = coverage(cuts[mode], values)
            results[mode] = summary
        panels[name] = dict(layouts=results, refusals=refusal_counts(panel.rows))
        print(name, models.keys[F.PRIMARY][:8], flush=True)
    T.independent(independent)
    doc = dict(
        format="stereo-score-1",
        scope="synthetic-test",
        pilot=pilot,
        selected=selection_key,
        inputs=sources,
        models=models.keys,
        calibration=cuts,
        bootstrap=RESAMPLES,
        primary=F.PRIMARY,
        results=panels,
    )
    return canonical(doc) + b"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "prior", "models", "selection"):
        p.add_argument(k, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    models, data, choice = selection(a.archive, a.prior, a.models, pilot=a.pilot)
    if a.verify or a.score:
        if choice != a.selection.read_bytes():
            raise ValueError("changed development selection")
    else:
        seal(a.selection, choice)
    print(parse(choice)["chosen"], digest(choice), flush=True)
    if a.score:
        raw = held_out(a.archive, models, data, digest(choice), pilot=a.pilot)
        if a.verify:
            if raw != a.score.read_bytes():
                raise ValueError("score mismatch")
        else:
            seal(a.score, raw)
        print(digest(raw))


if __name__ == "__main__":
    main()
