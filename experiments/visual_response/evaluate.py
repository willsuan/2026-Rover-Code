"""Select on development paths before reading the four paired interventions."""

from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np

from response_study import evaluate as ref, predict as old
from rover_dynamics import scores, motion
from rover_replay.records import parse, canonical, digest, seal

from . import features as F, response as R, record, predict as P, samples as T, window


def forecasts(model, history, plans):
    output = []
    for first in range(0, len(plans), 128):
        use = slice(first, first + 128)
        if model in ("identified", "fixed"):
            c = R.condition(history.take(use), fixed=model == "fixed")
        else:
            c = model.condition(history.take(use))
        output.append(c.predict(plans[use]).path)
    return np.concatenate(output)


def select(data, models, *, pilot=False):
    parts = ("fit-00", "fit-06") if pilot else record.TRAIN
    keys = {name: digest((data / (name + ".json")).read_bytes()) for name in parts}
    dev = T.load(data, ("dev",), pilot=pilot)
    h = dev.history()
    fits = {}
    validation = {}
    for kind in F.KINDS:
        model = P.Model.load(models, kind, pilot=pilot, selection=dev.selection)
        recipe = parse((models / kind / "model.json").read_bytes())
        if recipe["inputs"] != {**keys, **dev.keys}:
            raise ValueError("training split identity")
        for module in (F, R, P, window):
            if recipe["code"][module.__name__] != digest(
                Path(module.__file__).read_bytes()
            ):
                raise ValueError("different predictor")
        result = forecasts(model, h, dev.plan)
        validation[kind] = scores.describe(ref.measure(result, dev.path))
        if (
            abs(validation[kind]["objective_m"]["mean"] - recipe["best"]["objective"])
            > 3.0e-6
        ):
            raise ValueError("different development performance")
        fits[kind] = model
    chosen = min(F.KINDS, key=lambda k: validation[k]["objective_m"]["mean"])
    document = dict(
        format="response-camera-choice-1",
        scope="synthetic",
        pilot=pilot,
        selection=dev.selection,
        code=digest(Path(__file__).read_bytes()),
        chosen=chosen,
        models={k: v.key for k, v in fits.items()},
        data=dev.keys,
        validation=validation,
    )
    return fits, canonical(document) + b"\n"


def measure(groups, models, chosen, legacy, *, pilot):
    arm = old.Model.load(legacy / "hybrid")
    T.matched(groups)
    shared = groups["reference"]
    low = (
        ref.exposure(shared.history().actions)[1]
        if not pilot
        else np.arange(len(shared.plan)) == 0
    )
    scores_by_group = {}
    checks = {}
    for name, g in groups.items():
        h = g.history()
        plan = g.plan
        results = {k: forecasts(model, h, plan) for k, model in models.items()}
        for method in ("fixed", "identified"):
            results[method] = forecasts(method, h, plan)
        # Use the same earlier noisy six-encoder comparator as published.
        q = g.with_encoders()
        results["kinematic"] = motion.nominal(q)
        results["six"] = ref.forecasts(ref.observe(q), "hybrid", {"hybrid": arm})
        results["six_ideal"] = ref.forecasts(q, "hybrid", {"hybrid": arm})
        for mode in ("blind", "ideal"):
            results[mode] = forecasts(models[chosen], g.history(mode), plan)
        scores_by_group[name] = {
            k: ref.measure(path, g.path) for k, path in results.items()
        }
        checks[name] = {
            k: digest(np.ascontiguousarray(y, dtype="<f8").tobytes())
            for k, y in results.items()
        }

    def join(model):
        d = [scores_by_group[k][model] for k in record.HELD]
        return {field: np.mean([r[field] for r in d], axis=0) for field in d[0]}

    means = {k: join(k) for k in scores_by_group["reference"]}

    def relevant(x):
        return {
            k: x[k]
            for k in (
                "objective_m",
                "position_m",
                "yaw_rad",
                "after_zero_m",
                "runout_error_m",
            )
        }

    contrasts = {
        k: scores.paired(relevant(means[chosen]), relevant(other))
        for k, other in means.items()
        if k != chosen
    }
    return dict(
        legacy=arm.identity,
        paired=ref.summarize(means, low),
        differences=contrasts,
        forecasts=checks,
        groups={name: ref.summarize(x, low) for name, x in scores_by_group.items()},
    )


def score(root, models, choice, older, *, pilot):
    groups = {k: T.load(root, (k,), pilot=pilot) for k in record.HELD}
    spec = parse(choice)
    if any(g.selection != spec["selection"] for g in groups.values()):
        raise ValueError("different camera model")
    result = measure(groups, models, spec["chosen"], older, pilot=pilot)
    return (
        canonical(
            dict(
                format="response-camera-results-1",
                scope="synthetic",
                pilot=pilot,
                choice=digest(choice),
                primary=spec["chosen"],
                data={k: v.keys[k] for k, v in groups.items()},
                code={
                    m.__name__: digest(Path(m.__file__).read_bytes())
                    for m in (ref, scores, motion, old, T)
                },
                **result,
            )
        )
        + b"\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("samples", "models", "choice"):
        p.add_argument(k, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--earlier", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if bool(a.score) != bool(a.earlier):
        p.error("supply both the earlier predictor and score destination")
    models, choice = select(a.samples, a.models, pilot=a.pilot)
    if a.verify or a.score:
        if a.choice.read_bytes() != choice:
            raise ValueError("changed choice")
    else:
        seal(a.choice, choice)
    print(parse(choice)["chosen"], digest(choice), flush=True)
    if a.score:
        document = score(a.samples, models, choice, a.earlier, pilot=a.pilot)
        if a.verify:
            if document != a.score.read_bytes():
                raise ValueError("different forecasts")
        else:
            seal(a.score, document)
        print(digest(document))


if __name__ == "__main__":
    main()
