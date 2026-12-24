"""Select by development data, calibrate separately and score fresh paired drives."""

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
from rover_replay.records import digest, canonical, seal, parse
from visual_motion.evaluate import stats, paired, RESAMPLES
from wheel_localization.model import numeric
from . import (
    bounds,
    dataset as D,
    screen as S,
    render as R,
    protocol as P,
    predict as Q,
)


def code():
    return {
        **Q.source(),
        "bounds": digest(Path(bounds.__file__).read_bytes()),
        "evaluator": digest(Path(__file__).read_bytes()),
    }


def overview(y):
    if y.ndim != 3 or y.shape[-1] != 4 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("not a paired score")
    e = y[..., Q.END]
    mean = e.mean(0)
    return dict(
        ends=stats(mean),
        worst_view=stats(e.max(0)),
        path_mean=float(y[..., Q.PATH].mean()),
        over80=int((mean > 0.08).sum()),
        any_over80=int((e > 0.08).any(0).sum()),
        any_over200=int((e > 0.20).any(0).sum()),
        individual_over200=int((e > 0.20).sum()),
        missing=int(y[..., Q.MISSING].sum()),
        max_m=float(e.max()),
    )


def panel(data, chosen, cuts):
    # Average seed errors within each physical drive before comparing arms.
    if not data or {x.shape for x in data.values()} != {data[chosen].shape}:
        raise ValueError("unpaired recorded scores")
    values = Q.seed_means(dict(data))
    means = {k: x[..., Q.END].mean(0) for k, x in values.items()}

    def contrast(a, b):
        return paired(means[a], means[b])

    tests = {}
    for mode in P.I.MODES:
        first, hard, tail = (f"{mode}-{v}" for v in P.ARMS)
        tests[mode] = dict(
            hard_random=contrast(hard, first),
            tail_hard=contrast(tail, hard),
            hard_original=contrast(hard, "original-" + mode),
            by_seed={
                str(k): contrast(Q.seed_name(hard, k), Q.seed_name(first, k))
                for k in P.SEEDS
            },
        )
    tests["chosen"] = {
        k: contrast(chosen, k)
        for k in ("original-dual", "original-mono", "ground", "stereo")
    }
    return dict(
        arms={k: overview(v) for k, v in values.items()},
        effects=tests,
        calibration=bounds.check(cuts, values[chosen]),
    )


def collect(inputs, choice):
    cal = inputs.paired("cal")
    D.independent(*choice.training, cal[0])
    single = {choice.winner: choice.nets[choice.winner]}
    data = np.stack([Q.measure(x, single)[choice.winner] for x in cal])
    cuts = bounds.fit(data)
    keys = {k: v for x in cal for k, v in x.keys.items()}
    doc = (
        canonical(
            dict(
                format="slip-calibration-1",
                scope="synthetic",
                pilot=inputs.pilot,
                code=code(),
                choice=digest(choice.raw),
                inputs=keys,
                score_id=digest(numeric({"drives": data})),
                cuts=cuts,
            )
        )
        + b"\n"
    )
    return cal[0], doc


def view_scores(collection, nets):
    records = []
    for view in collection:
        records.append(Q.measure(view, nets))
    return {k: np.stack([x[k] for x in records]) for k in records[0]}


def pair_splits(cubes):
    if len(cubes) != len(S.TEST):
        raise ValueError("missing cohort")
    names = list(cubes[0])
    if any(list(x) != names for x in cubes):
        raise ValueError("different models")
    groups = {k: {} for k in S.SETS}
    for name in names:
        arrays = [q[name] for q in cubes]
        if len({v.shape for v in arrays}) != 1 or arrays[0].shape[1] % 2:
            raise ValueError("unbalanced groups")
        for j, g in enumerate(S.SETS):
            groups[g][name] = np.concatenate(
                [np.split(v, 2, axis=1)[j] for v in arrays], axis=1
            )
    return groups


def test(inputs, choice, calibration, raw_calibration):
    cuts = parse(raw_calibration)["cuts"]
    ordinary = inputs.load(R.ORDINARY)
    ids = [*choice.training, calibration, ordinary]
    D.independent(*ids)
    keys = dict(ordinary.keys)
    index = {R.ORDINARY: list(ordinary.identities)}
    cubes = []
    views = (*R.VIEWS, *R.EXTRA)
    for cohort in S.TEST:
        samples = inputs.paired(cohort, extra=True)
        ids.append(samples[0])
        D.independent(*ids)
        keys.update({k: v for d in samples for k, v in d.keys.items()})
        index[cohort] = list(samples[0].identities)
        cubes.append(view_scores(samples, choice.nets))
    reports = {}
    scores = {}
    for group, data in pair_splits(cubes).items():

        def report(section):
            return panel({k: x[section] for k, x in data.items()}, choice.winner, cuts)

        reports[group] = dict(
            main=report(slice(0, len(R.VIEWS))),
            views={key: report(slice(i, i + 1)) for i, key in enumerate(views)},
        )
        scores.update({f"{group}_{k}": x for k, x in data.items()})
    intro = view_scores([ordinary], choice.nets)
    reports[R.ORDINARY] = panel(intro, choice.winner, cuts)
    scores.update({f"{R.ORDINARY}_{k}": x for k, x in intro.items()})
    payload = numeric(scores)
    meta = dict(
        format="slip-test-1",
        scope="synthetic",
        pilot=inputs.pilot,
        code=code(),
        scores=digest(payload),
        inputs=keys,
        drives=index,
        choice=digest(choice.raw),
        calibration=digest(raw_calibration),
        winner=choice.winner,
        views=list(views),
        groups=list(S.SETS),
        columns=["end_m", "path_m", "integrated_scale_m", "missing"],
        paired_bootstrap=RESAMPLES,
        primary=reports["hard"]["main"]["effects"]["dual"]["hard_random"],
        results=reports,
    )
    return canonical(meta) + b"\n", payload


def save(path, data, verify):
    if verify:
        if path.read_bytes() != data:
            raise ValueError("changed result " + path.name)
    else:
        seal(path, data)
    print(path.name, digest(data), flush=True)


def run(inputs, models, out, *, score=False, verify=False):
    choice = Q.select(inputs, models)
    save(out / "choice.json", choice.raw, score or verify)
    cal, raw = collect(inputs, choice)
    save(out / "calibration.json", raw, score or verify)
    print(choice.winner, flush=True)
    if score:
        report, measurements = test(inputs, choice, cal, raw)
        save(out / "errors.npz", measurements, verify)
        save(out / "results.json", report, verify)
        print(parse(report)["primary"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "rendered", "earlier", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    inputs = D.Inputs(args.search, args.rendered, args.earlier, args.pilot)
    run(inputs, args.models, args.out, score=args.score, verify=args.verify)


if __name__ == "__main__":
    main()
