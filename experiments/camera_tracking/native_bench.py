"""Compare the entire camera planner on a fixed set of measured histories."""

from __future__ import annotations
from collections import defaultdict
import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from rover_replay.records import parse, canonical, digest, seal
from trajectory_study import planner, trials, route
from visual_motion.scene import identify
from visual_response import native, profile
from . import bench as B, policy

ARMS = ("reference", "standard", "standard_shared", "rational", "rational_shared")
EPSILON = 1.0e-4
REQUEST = 0.001


def order(i):
    return tuple(ARMS[B.ARMS.index(k)] for k in B.order(i))


def model_bank():
    source = profile.load()
    out = {"reference": source}
    for k in ARMS[1:]:
        out[k] = native.Model(
            source, share=k.endswith("_shared"), rational=k.startswith("rational")
        )
    return out


def key(x):
    return identify([x.requests, x.predicted, np.asarray([x.objective])])


class Trace:
    def __init__(self, model):
        self.model = model
        self.history = None
        self.inputs = []
        self.outputs = []
        self.steps = 0

    def condition(self, h):
        if self.history is not None:
            raise ValueError("second history fit")
        self.history = self.model.condition(h)
        return self

    def predict(self, plans):
        if isinstance(self.history, native.State):
            result, count = self.history.evaluate(plans)
            self.steps += count
        else:
            result = self.history.predict(plans)
            self.steps += len(plans) * plans.shape[1]
        self.inputs.append(plans)
        self.outputs.append(result.path)
        return result


def decision(case, model):
    return policy.decision(
        "learned", case.target, case.commands, case.motion, case.previous, model
    )


def trace(case, model, original):
    reader = Trace(model)
    checked = decision(case, reader)
    if (
        tuple(map(len, reader.inputs)) != B.BATCHES
        or checked.candidates != sum(B.BATCHES)
        or key(original) != key(checked)
        or original.missing
        or reader.steps <= 0
    ):
        raise ValueError("timed search does not match traced solver")
    return reader


def differences(a, b):
    d = np.abs(a - b)
    return float(np.hypot(d[..., 0], d[..., 1]).max()), float(d[..., 2].max())


def compare(case, source, observed, answers):
    goal = case.query()
    ref = answers["reference"]
    log = observed["reference"]
    points = np.concatenate(log.outputs)
    candidate = np.concatenate([answers[k].requests[None] for k in ARMS])
    labels = source.predict(candidate).path
    costs = planner.objective(goal, candidate, labels, trials.SEARCH)
    if not np.isclose(costs[0], ref.objective, atol=1.0e-6, rtol=1.0e-5):
        raise ValueError("batched reference disagreement")
    results = {}
    for j, k in enumerate(ARMS):
        v = answers[k]
        o = observed[k]
        # Query the reference offers verbatim. A changed first line search
        # can otherwise change all the later inputs to the comparison.
        aligned = (
            points
            if j == 0
            else np.concatenate([o.history.predict(p).path for p in log.inputs])
        )
        pos, yaw = differences(aligned, points)
        path, angle = differences(ref.predicted, v.predicted)
        speed = np.abs(v.requests - ref.requests)
        peak = float(speed.max())
        first = float(speed[: route.INTERVALS].max())
        if not np.isfinite(
            [pos, yaw, path, angle, peak, first, costs[j], v.objective]
        ).all():
            raise ValueError("invalid comparison")
        results[k] = dict(
            identity=key(v),
            steps=o.steps,
            matched_position_m=pos,
            matched_heading_rad=yaw,
            selected_position_m=path,
            selected_heading_rad=angle,
            request_mps=peak,
            next_mps=first,
            objective=float(v.objective),
            reference_gap=float(costs[j] - costs[0]),
            matched_material=max(pos, yaw) >= EPSILON,
            request_material=peak >= REQUEST,
            next_material=first >= REQUEST,
            identical=peak == 0.0,
        )
    return results


def measure(case, models, times, order_index):
    answers = {}
    for k in order(order_index):
        net = models[k]
        start = perf_counter_ns()
        actual = decision(case, net)
        elapsed = perf_counter_ns() - start
        times[k].append(elapsed)
        answers[k] = actual
    observed = {k: trace(case, models[k], answers[k]) for k in ARMS}
    return compare(case, observed["reference"].history, observed, answers)


def describe(records):
    result = {}
    for k in ARMS:
        values = [r["outputs"][k] for r in records]

        def table(name):
            a = np.array([y[name] for y in values])
            return dict(
                mean=float(a.mean()),
                p95=float(np.percentile(a, 95)),
                maximum=float(a.max()),
                minimum=float(a.min()),
            )

        flags = {
            f: sum(v[f] for v in values)
            for f in (
                "matched_material",
                "request_material",
                "next_material",
                "identical",
            )
        }
        fields = {
            f: table(f)
            for f in (
                "matched_position_m",
                "matched_heading_rad",
                "selected_position_m",
                "selected_heading_rad",
                "request_mps",
                "next_mps",
                "reference_gap",
            )
        }
        result[k] = dict(
            n=len(values), **flags, **fields, steps=sum(y["steps"] for y in values)
        )
    return result


def timing(clock, records):
    table = {}
    base = np.array(clock["reference"], dtype=float)
    epochs = np.array([r["step"] for r in records])
    for k in ARMS:
        y = np.array(clock[k])
        if y.shape != epochs.shape or np.any(y <= 0):
            raise ValueError("invalid timing trace")
        table[k] = dict(
            all=B.latency({"decision": y})["decision"],
            by_epoch={
                str(t): B.latency({"decision": y[epochs == t]})["decision"]
                for t in sorted(set(epochs))
            },
            faster=int((y < base).sum()),
            paired_median_ms=float(np.median(y - base) / 1.0e6),
        )
    return table


def identity():
    src = Path(__file__).resolve().parents[2] / "tools" / "response_native"
    paths = [
        src / p
        for p in (
            "binding.cpp",
            "decoder.hpp",
            "matrix.hpp",
            "prefix.hpp",
            "CMakeLists.txt",
        )
    ]
    paths += [src.parent / "world_native" / "motion.hpp"]
    paths += [
        Path(q)
        for q in (
            __file__,
            native.__file__,
            B.__file__,
            policy.__file__,
            planner.__file__,
        )
    ]
    return {p.name: digest(p.read_bytes()) for p in paths}


def run(root, reference):
    bank = model_bank()
    src = B.archive.source(root, "combined", "camera", pilot=False)
    stage = src.recipe["settings"]["taper"]
    raw = reference.read_bytes()
    control = parse(raw)
    previous = control["decisions"]
    if (
        canonical(control) + b"\n" != raw
        or control["pilot"] is not False
        or control["format"] != "camera-decision-cost-1"
        or control["chosen"] != "recurrent"
        or control["archive"] != src.inventory()[1]
        or control["selection"] != parse(profile.PATH.read_bytes())["choice"]
        or control["code"] != digest(Path(B.__file__).read_bytes())
        or control["batches"] != list(B.BATCHES)
    ):
        raise ValueError("incorrect reference panel")
    records = []
    clock = defaultdict(list)
    for row, raw_data in src.read():
        x = {k: v[0] for k, v in raw_data.items()}
        for case in B.cases(row, x, stage):
            order_index = len(records)
            data = measure(case, bank, clock, order_index)
            i = row["index"]
            step = case.target.interval
            a, b, baseline = previous[order_index]
            if (a, b) != (i, step) or baseline["recurrent"] != data["reference"][
                "identity"
            ]:
                raise ValueError("different solver or drive")
            records.append(dict(drive=i, step=step, outputs=data))
        if row["index"] % 16 == 0:
            print(row["index"], len(records), flush=True)
    if not records or len(previous) != len(records):
        raise ValueError("incomplete history")
    result = dict(
        format="response-native-1",
        scope="synthetic",
        reference=digest(raw),
        model=profile.PROFILE,
        backend=bank["rational"].backend,
        source=identity(),
        inputs=src.inventory()[1],
        thresholds=dict(path=EPSILON, request_mps=REQUEST),
        records=records,
        summary=describe(records),
    )
    wall = dict(
        platform=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
        elapsed_ms=timing(clock, records),
    )
    return result, wall


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "reference", "report", "times"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report, elapsed = run(a.root, a.reference)
    data = canonical(report) + b"\n"
    if a.verify:
        if a.report.read_bytes() != data:
            raise ValueError("different replay")
    else:
        seal(a.report, data)
    seal(a.times, canonical(dict(elapsed, report=digest(data))) + b"\n")
    print(digest(data), len(report["records"]))
    for k, v in report["summary"].items():
        print(
            k,
            v["matched_material"],
            v["request_material"],
            v["next_material"],
            elapsed["elapsed_ms"][k]["all"],
        )


if __name__ == "__main__":
    main()
