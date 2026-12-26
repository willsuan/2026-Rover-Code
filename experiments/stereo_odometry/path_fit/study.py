"""Fit on original development recordings, seal each forecast, then score separately."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import audit
from ..centres import metrics, recording, study as earlier
from ..exposure_transfer import capture, faults
from ..trails import drift, measure, record, timing
from . import fit, geometry, model


def sources():
    return {
        m.__name__: digest(Path(m.__file__).read_bytes())
        for m in (
            audit,
            metrics,
            recording,
            earlier,
            drift,
            measure,
            fit,
            geometry,
            model,
        )
    } | {"study": digest(Path(__file__).read_bytes())}


def receive(root, prior, section, view):
    source, key = recording.reference(root, prior, section, view)
    rows = source["observations"]
    earlier.validate(rows)
    return rows, key["exposures"]


def train(root, prior, folder, *, verify=False):
    routes = {}
    inputs = {}
    for n in fit.TRAINING:
        rows, inputs[str(n)] = receive(root, prior, n, "original")
        _, gps = record.route(n).reference(root)
        routes[n] = geometry.Route.observed(rows, gps)
    result = fit.compare(
        routes, progress=lambda *x: print(*x, file=sys.stderr, flush=True)
    )
    return capture.write(
        folder / "fit.json",
        dict(format="stereo-path-fit-1", inputs=inputs, code=sources(), **result),
        verify,
    )


def frozen(folder, expected):
    raw = (folder / "fit.json").read_bytes()
    lock = parse(raw)
    if (
        not expected
        or digest(raw) != expected
        or canonical(lock) != raw
        or lock["format"] != "stereo-path-fit-1"
        or lock["code"] != sources()
        or set(lock["inputs"]) != set(map(str, fit.TRAINING))
        or lock["selection"] != fit.choose(lock["validation"])
        or set(lock["models"]) != set(model.WIDTH)
    ):
        raise ValueError("unknown fit or code")
    factor = float(np.median([lock["ratios"][str(n)] for n in fit.TRAINING]))
    corrections = {}
    for name, item in lock["models"].items():
        c = item["fitted"]
        if c["family"] != name or c["scale"] != (1.0 if name == "factory" else factor):
            raise ValueError("incorrect stereo scale")
        corrections[name] = model.Correction(name, c["scale"], tuple(c["weights"]))
    return lock, corrections


def predict(rows, corrections):
    outputs = {}
    receipts = {}
    for name, correction in corrections.items():
        output = model.apply(correction, rows)
        if name == "factory" and canonical(output) != canonical(rows):
            raise ValueError("factory observations changed")
        if any(
            x["accepted"] != y["accepted"] or x["reason"] != y["reason"]
            for x, y in zip(rows, output, strict=True)
        ):
            raise ValueError("revised support")
        outputs[name] = output
        receipts[name] = digest(canonical(output))
    return outputs, receipts


def gather(root, prior, folder, split, expected, *, verify=False):
    lock, corrections = frozen(folder, expected)
    receipts = {}
    histories = {}
    for section, view, _ in earlier.cases(split):
        rows, identity = receive(root, prior, section, view)
        if (
            split == "dev"
            and view == "original"
            and lock["inputs"][str(section)] != identity
        ):
            raise ValueError("development observations changed")
        output, keys = predict(rows, corrections)
        histories[section, view] = output
        receipts[f"{section:02d}-{view}"] = dict(source=identity, predicted=keys)
    report = dict(
        format="path-increments-1",
        split=split,
        fit=expected,
        forecasts=receipts,
    )
    key = capture.write(folder / f"{split}-camera.json", report, verify)
    return lock, histories, key


def distance_gate(views):
    if set(views) != set(faults.VIEWS):
        raise ValueError("need all views")
    checks = dict(
        coverage=all(
            v["prefix"]["complete"] and not v["steps"]["test"]["lost"]
            for v in views.values()
        ),
        steps=all(not v["steps"]["test"]["new_over_1m"] for v in views.values()),
        success=all(
            100 * (w["stock"]["success"] - w["test"]["success"]) <= w["possible"]
            for v in views.values()
            for w in [v["windows"]["10"]]
        ),
        horizontal=all(
            v["prefix"]["test"][field] <= 1.05 * v["prefix"]["stock"][field]
            for field in ("rms_horizontal_m", "end_horizontal_m")
            for v in views.values()
        ),
        available=all(
            w["paired"] > 0 for v in views.values() for w in v["windows"].values()
        ),
    )
    if checks["available"]:
        for length, key, target in (
            ("10", "median", 0.75),
            ("10", "p95", 0.85),
            ("25", "p95", 0.85),
        ):
            base, test = (
                np.array(
                    [
                        views[v]["windows"][length][name]["paired_m"][key]
                        for v in faults.VIEWS
                    ]
                )
                for name in ("stock", "test")
            )
            checks[f"recorded_{length}_{key}"] = bool(test[0] <= target * base[0])
            checks[f"disturbed_{length}_{key}"] = bool(
                test[1:].mean() <= target * base[1:].mean()
            )
    return dict(passed=all(checks.values()), checks=checks)


def assess(initial, gps, streams):
    scales = dict(stock=1.0, test=1.0)
    comparisons = {}
    for name in streams:
        if name == "factory":
            continue
        comparisons[name] = {}
        for other in ("factory", "scalar"):
            if name != other:
                pair = dict(stock=streams[other], test=streams[name])
                comparisons[name][other] = metrics.measurements(
                    pair, initial, gps, scales
                )
    chains = {name: measure.Chain.from_rows(rows) for name, rows in streams.items()}
    _, targets = geometry.targets(gps, chains["factory"])
    angle = {
        str(t.length): {
            name: audit.stats(np.rad2deg(np.abs(t.error(chain.xyz, None)[0]) * t.sigma))
            for name, chain in chains.items()
        }
        for t in targets
    }
    return dict(comparisons=comparisons, angle_deg=angle)


def score(root, folder, split, lock, histories, source, *, verify=False):
    if set(histories) != {(n, v) for n, v, _ in earlier.cases(split)}:
        raise ValueError("missing forecast")
    choice = lock["selection"]
    reports = {}
    decision = {}
    for n, view in histories:
        if view != "original":
            continue
        initial, gps = record.route(n).reference(root)
        table = {
            v: assess(initial, gps, rows)
            for (k, v), rows in histories.items()
            if k == n
        }
        reports[str(n)] = table
        if split == "eval":
            results = {
                base: metrics.criteria(
                    {
                        v: r["comparisons"][choice["primary"]][base]
                        for v, r in table.items()
                    }
                )
                for base in ("factory", "scalar")
            }
            scalar = distance_gate(
                {v: r["comparisons"]["scalar"]["factory"] for v, r in table.items()}
            )
            decision[str(n)] = dict(
                angular=results,
                scalar=scalar,
                qualified=choice["qualified"],
                passed=choice["qualified"]
                and all(v["passed"] for v in results.values()),
            )
    return capture.write(
        folder / f"{split}-metrics.json",
        dict(
            format="path-metrics-1",
            split=split,
            predictions=source,
            selection=choice,
            results=reports,
            decision=decision,
        ),
        verify,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("fit", "capture", "score"))
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", help="SHA-256 of the frozen fit")
    p.add_argument("--split", choices=("dev", "eval"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    timing.preflight()
    if a.command == "fit":
        if a.fit or a.split:
            p.error("fit uses only original development observations")
        print(train(a.root, a.prior, a.folder, verify=a.verify))
        return
    if not a.fit or not a.split:
        p.error("both --fit and --split are required")
    lock, streams, key = gather(
        a.root,
        a.prior,
        a.folder,
        a.split,
        a.fit,
        verify=a.verify or a.command == "score",
    )
    if a.command == "score":
        key = score(a.root, a.folder, a.split, lock, streams, key, verify=a.verify)
    print(key)


if __name__ == "__main__":
    main()
