"""Freeze the angular selection before testing on previously studied routes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import attitude, audit
from ..centres import metrics, recording, study as earlier
from ..exposure_transfer import capture
from ..path_fit import geometry, model
from ..trails import drift, measure, record, timing
from . import angles, observations, stream, support


def sources():
    files = (
        attitude,
        audit,
        metrics,
        recording,
        earlier,
        geometry,
        model,
        drift,
        measure,
        record,
        angles,
        observations,
        stream,
        support,
    )
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in files} | {
        "study": digest(Path(__file__).read_bytes())
    }


def forecast(rows, events, methods):
    if not methods or not set(methods).issubset(angles.TRIALS):
        raise ValueError("unknown angular model")
    updates = {}
    outputs = dict(stock=rows)
    diagnostics = {}
    for name in methods:
        family, gain = angles.TRIALS[name]
        if family not in updates:
            updates[family] = [(e["end"], angles.adjust(e, family)) for e in events]
        trial, info = angles.apply(rows, updates[family], gain)
        earlier.validate(trial)
        outputs[name] = trial
        diagnostics[name] = info
    return outputs, diagnostics


def choose(values):
    expected = {(str(n), v) for n, v, _ in earlier.cases("dev")}
    if {(n, v) for n, section in values.items() for v in section} != expected:
        raise ValueError("incomplete development views")
    names = ("stock", *angles.TRIALS)
    scores = {}
    costs = {}
    for k in names:
        sections = {}
        for n in sorted(values):
            section = values[n]
            series = [section[v][k] for v in sorted(section)]
            if not all(np.isfinite(series)) or min(series) < 0:
                raise ValueError("invalid shape loss")
            sections[n] = float(np.mean(series))
        scores[k] = sections
        costs[k] = float(np.mean(list(sections.values())))
    best = min(angles.TRIALS, key=costs.__getitem__)
    wins = sum(scores[best][n] < scores["stock"][n] for n in values)
    return dict(
        primary=best,
        costs=costs,
        sections=scores,
        qualified=wins >= 2 and costs[best] <= 0.95 * costs["stock"],
    )


def factor(ratios):
    if set(ratios) != set(map(str, recording.DEVELOPMENT)):
        raise ValueError("unexpected distance sections")
    if any(not 0.8 <= r <= 1.2 for r in ratios.values()):
        raise ValueError("unexpected development ratio")
    return float(np.median(list(ratios.values())))


def frozen(folder, expected):
    raw = (folder / "choice.json").read_bytes()
    data = parse(raw)
    if (
        not expected
        or digest(raw) != expected
        or canonical(data) != raw
        or data["format"] != "distant-selection-1"
        or data["forecasts"] != digest((folder / "dev-forecasts.json").read_bytes())
        or data["code"] != sources()
        or data["selection"] != choose(data["scores"])
        or data["factor"] != factor(data["ratios"])
    ):
        raise ValueError("different angular selection")
    return data


def gather(root, prior, folder, split, selection, *, verify=False):
    if split == "eval":
        lock = frozen(folder, selection)
        methods = (lock["selection"]["primary"],)
    elif split == "dev" and selection is None:
        lock = None
        methods = tuple(angles.TRIALS)
    else:
        raise ValueError("inconsistent split or model")
    histories, tracks = observations.gather(
        root, prior, folder, split, selection=selection
    )
    outputs = {}
    manifest = {}
    for case, (rows, events) in histories.items():
        trials, info = forecast(rows, events, methods)
        outputs[case] = trials
        n, v = case
        manifest[f"{n:02d}-{v}"] = dict(
            updates=info,
            motion={name: digest(canonical(x)) for name, x in trials.items()},
        )
    key = capture.write(
        folder / f"{split}-forecasts.json",
        dict(
            format="distant-forecasts-1",
            code=sources(),
            split=split,
            tracks=tracks,
            selection=selection,
            cases=manifest,
        ),
        verify,
    )
    return lock, outputs, key


def shape(gps, trials):
    chains = {k: measure.Chain.from_rows(rows) for k, rows in trials.items()}
    _, targets = geometry.targets(gps, chains["stock"])
    if {t.length for t in targets} != {10, 25, 50, 100}:
        raise ValueError("missing angle horizon")
    stats = {}
    values = {}
    for k, chain in chains.items():
        if not np.array_equal(chain.segments, chains["stock"].segments):
            raise ValueError("changed angular coverage")
        errors = {}
        degrees = {}
        for t in targets:
            normalized = np.abs(t.error(chain.xyz, None)[0])
            errors[t.length] = np.percentile(normalized, [50, 95])
            degrees[str(t.length)] = audit.stats(np.rad2deg(t.sigma * normalized))
        values[k] = float(np.mean(list(errors.values())))
        stats[k] = degrees
    return values, stats


def assess(initial, gps, trials, factor=None):
    values, turns = shape(gps, trials)
    pairs = {}
    for name, candidate in trials.items():
        if name == "stock":
            continue
        histories = dict(stock=trials["stock"], test=candidate)
        cases = {"factory": 1.0}
        if factor is not None:
            cases["scaled"] = factor
        pairs[name] = {
            label: metrics.measurements(histories, initial, gps, dict(stock=s, test=s))
            for label, s in cases.items()
        }
    return dict(scores=values, angles_deg=turns, metrics=pairs)


def score(root, folder, split, lock, histories, forecasts, *, verify=False):
    if set(histories) != {(n, v) for n, v, _ in earlier.cases(split)}:
        raise ValueError("incomplete camera split")
    if (lock is None) != (split == "dev"):
        raise ValueError("missing selection")
    results, decision, ratios, validation = {}, {}, {}, {}
    for n, view in histories:
        if view != "original":
            continue
        initial, gps = record.route(n).reference(root)
        table = {
            v: assess(initial, gps, series, None if lock is None else lock["factor"])
            for (section, v), series in histories.items()
            if section == n
        }
        results[str(n)] = table
        if lock is None:
            rows = histories[n, view]["stock"]
            ratios[str(n)] = measure.ratio(gps, measure.Chain.from_rows(rows))
            validation[str(n)] = {v: row["scores"] for v, row in table.items()}
        else:
            name = lock["selection"]["primary"]
            decision[str(n)] = metrics.criteria(
                {v: row["metrics"][name]["factory"] for v, row in table.items()}
            )
    if lock is None:
        lock = dict(
            format="distant-selection-1",
            code=sources(),
            forecasts=forecasts,
            scores=validation,
            selection=choose(validation),
            ratios=ratios,
            factor=factor(ratios),
        )
        capture.write(folder / "choice.json", lock, verify)
    passed = (
        None
        if split == "dev"
        else lock["selection"]["qualified"]
        and all(x["passed"] for x in decision.values())
    )
    return capture.write(
        folder / f"{split}-report.json",
        dict(
            format="distant-assessment-1",
            split=split,
            forecasts=forecasts,
            choice=digest(canonical(lock)),
            results=results,
            decision=decision,
            passed=passed,
        ),
        verify,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("capture", "score"))
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "eval"))
    p.add_argument("--selection", help="digest of choice.json, required for eval")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    timing.preflight()
    lock, observed, key = gather(
        a.root,
        a.prior,
        a.folder,
        a.split,
        a.selection,
        verify=a.verify or a.command == "score",
    )
    if a.command == "score":
        key = score(a.root, a.folder, a.split, lock, observed, key, verify=a.verify)
        if a.split == "dev":
            print("selection", digest((a.folder / "choice.json").read_bytes()))
    print(key)


if __name__ == "__main__":
    main()
