"""Fit on development or audit the locked retrospective replay."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, parse, digest

from .. import train, audit
from . import radius, monitor, tape, replay, verify


def source():
    paths = [Path(__file__), Path(__file__).with_name("PROTOCOL.md")]
    paths.extend(Path(m.__file__) for m in (radius, monitor, tape, replay, verify))
    return {p.name: digest(p.read_bytes()) for p in paths}


def out_of_file(t):
    result = np.empty_like(t.error)
    if len(np.unique(t.route)) < 2:
        raise ValueError("need more than one file to validate")
    for i in np.unique(t.route):
        ix = t.route != i
        model = radius.fit(t.x[ix], t.error[ix])
        result[~ix] = model(t.x[~ix])
    return result


def develop(src, key):
    t = src.pack("dev")
    prediction = out_of_file(t)
    fitted = radius.fit(t.x, t.error)
    trace = replay.issue(t, prediction, "normal")
    count = verify.audit(t, prediction, "normal", trace)
    return dict(
        format="radius-development-1",
        selection=key,
        source=source(),
        features=list(radius.INPUTS),
        coefficients=list(fitted.coefficients),
        checked=count,
        by_file=replay.results(t, trace),
    )


def run(src, args):
    reviewed = audit.audit(
        args.data,
        args.evaluation,
        args.evaluation / "selection.json",
        args.selection,
        args.comparison,
    )
    raw = audit.verified(args.out / "development.json", args.lock)
    if canonical(develop(src, args.selection)) != raw:
        raise ValueError("different development computation")
    comparison = parse(
        audit.verified(args.evaluation / "comparison.json", args.comparison)
    )
    model = radius.Model(tuple(parse(raw)["coefficients"]))
    sites = {}
    predictions = {}
    calls = 0
    for part in ("grass", "gravel"):
        sites[part] = {}
        for trial in ("observed", "frozen"):
            record = src.pack(part, trial, comparison)
            prior = model(record.x)
            totals = {}
            for treatment in replay.REPORTS:
                trace = replay.issue(record, prior, treatment)
                calls += verify.audit(record, prior, treatment, trace)
                totals[treatment] = replay.results(record, trace)
                for name, v in dict(count=trace.count, **trace.predictions).items():
                    predictions["-".join((part, trial, treatment, name))] = v
            sites[part][trial] = totals
    traces = train.write(
        args.out / "radii.npz", train.numeric(predictions), args.verify
    )
    return dict(
        format="radius-replay-1",
        selection=args.selection,
        comparison=args.comparison,
        development=args.lock,
        audit=digest(canonical(reviewed)),
        radii=traces,
        checked=calls,
        sites=sites,
        **replay.decision(sites),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("development", "replay"))
    for name in ("data", "models", "evaluation", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--selection", required=True)
    p.add_argument("--comparison")
    p.add_argument("--lock")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    train.setup(train.SEEDS[0])
    source = tape.Source.open(a.data, a.evaluation, a.models, a.selection)
    if a.phase == "development" and not (a.comparison or a.lock):
        record = develop(source, a.selection)
    elif a.phase == "replay" and a.comparison and a.lock:
        record = run(source, a)
    else:
        p.error("supply the comparison and development hashes for replay only")
    print(
        record["checked"],
        train.write(a.out / (a.phase + ".json"), canonical(record), a.verify),
    )
    if a.phase == "replay":
        print(record["checks"])


if __name__ == "__main__":
    main()
