"""Rebuild and verify every original surface observation and single-arm review."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from grip_recourse.bench import timed
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse
from static_witness import trial as T, single as S, evidence as E
from study_io.blocks import Archive

from . import depth as D, reader as R, timing

EVENTS = ("capture", "compared", "missing", "localized", "withdrawn")
EXPOSURES = T.EXPOSURES


def checked(expected, actual):
    """Check every coordinate and the original crop, before any scoring."""
    signatures = []
    for older, newer in zip(expected, actual, strict=True):
        for a, b in ((older, newer), (older.crop, newer.crop)):
            if a is None and b is None:
                signatures.append(None)
                continue
            if (
                a is None
                or b is None
                or canonical(a.describe()) != canonical(b.describe())
                or a.points.shape != b.points.shape
                or a.points.dtype != b.points.dtype
                or a.points.tobytes() != b.points.tobytes()
            ):
                raise ValueError("stationary support measurement changed")
            signatures.append([b.describe(), digest(b.points.tobytes())])
    return digest(canonical(signatures))


def active(record):
    data = record["evidence"]
    return data is not None and data["correction_mm"] > E.IGNORE_MM


def clocks(old, prepared, receipt, source, current, observed, window, step):
    change = T.change(observed, "history")
    target = S.expected(observed)["evidence"]
    captured = window.inputs[:2]

    def original():
        before = E.clouds(*old, 9) if old is not None else None
        return E.measure(before, E.clouds(*captured, 5), change)

    def cached():
        return E.measure(source, E.clouds(*captured, 5), change)

    def cold():
        return D.stage(old, *captured, change, receipt)

    def warm():
        return D.stage(prepared, *captured, change, receipt)

    def nearest():
        return E.measure(source, current, change)

    def optimized():
        return D.measure(prepared, current, change)

    methods = (original, cached, cold, warm, nearest, optimized)
    elapsed = {}
    i = step % len(methods)
    for f in methods[i:] + methods[:i]:
        measurement, dt = timed(f)
        if canonical(measurement) != canonical(target):
            raise ValueError("timed depth measurement changed")
        elapsed[f.__name__] = dt.tolist()
    return dict(usable=target["reason"] == "ok", times=elapsed)


def evaluate(part, original, inputs, pilot):
    """Regenerate the original result first. No hardware or added streams."""
    row, payload = T.evaluate(part, original["index"], inputs, pilot, collect=True)
    if canonical(row) != canonical(original):
        raise ValueError("original static release is not reproducible")
    result = dict(
        index=row["index"],
        previous=digest(canonical(original)),
        before=None,
        after={},
        single={},
    )
    elapsed = dict(preparation=None, cases={})
    if payload is None:
        return result, elapsed
    item, _, run, obs, cameras, frames = payload
    spec, _, depth = T.O.calibrate.unpack(item)
    earlier = spec["cameras"], depth
    receipt = row["sources"]["before"]
    if T.G.fingerprint(depth) != receipt:
        raise ValueError("changed pre-pickup depth history")
    prior_cloud = E.clouds(*earlier, 9)
    source, preparation = timed(lambda: D.Source.prepare(earlier, receipt))
    elapsed["preparation"] = preparation.tolist()
    result["before"] = checked(prior_cloud, source.clouds)
    measurements = {}
    for tag, exposure in frames.items():
        if T.S.sensor(cameras, exposure) != row["sources"][tag]:
            raise ValueError("changed depth or auxiliary measurement")
        reference = E.clouds(cameras, exposure.depth, 5)
        result["after"][tag] = checked(
            reference, source.current(cameras, exposure.depth, receipt)
        )
        measurements[tag] = reference
    slides = T.O.gripper(run.result.get("trace", ()), obs)
    bank = S.rotation.Bank.build(cache=False)
    for i, key in enumerate(T.CASES):
        stream = T.exposure(key)
        data = frames[stream]
        window = T.L.Window(
            cameras,
            data.depth,
            slides,
            data.images,
            row["plan"]["marker_mm"],
            inputs.profile,
            inputs.centers,
            T.S.clock(obs.timestamps()),
        )
        if key.startswith("missing_"):
            old, prepared, identity, before = None, None, None, None
        else:
            old, prepared, identity, before = earlier, source, receipt, prior_cloud
        observed = row["observed"][key]
        if active(observed):
            elapsed["cases"][key] = clocks(
                old,
                prepared,
                identity,
                before,
                measurements[stream],
                observed,
                window,
                i + row["index"],
            )
        answer = R.assess(
            prepared,
            identity,
            window,
            observed["reference"]["feedback"],
            inputs.models,
            bank,
        )
        S.verify(answer, observed)
        result["single"][key] = digest(canonical(answer))
    return result, elapsed


def vector(record, previous):
    seen = bool(previous["observed"])
    if (
        record["index"] != previous["index"]
        or record["previous"] != digest(canonical(previous))
        or record["single"] != previous["single"]
        or set(record["after"]) != (set(EXPOSURES) if seen else set())
        or (record["before"] is not None) != seen
        or any(not isinstance(v, str) or len(v) != 64 for v in record["after"].values())
    ):
        raise ValueError("changed numerical audit")
    records = previous["observed"]
    compared = sum(active(r) for r in records.values())
    missing = sum(active(r) and k.startswith("missing_") for k, r in records.items())
    solved = sum(
        r["methods"]["learned"]["reason"] == "accepted" for r in records.values()
    )
    withheld = sum(
        r["methods"]["history"]["reason"] == "accepted"
        and r["methods"]["learned"]["reason"] != "accepted"
        for r in records.values()
    )
    return np.array([seen, compared, missing, solved, withheld], np.uint8)


def repository(folder, part, identity, pilot):
    sizes = T.G.PILOT_SIZES if pilot else T.G.SIZES
    recipe = dict(
        format="surface-runtime-block-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        previous=identity,
        groups=sizes[part],
        chunk=4 if pilot else 8,
        events=list(EVENTS),
        code=T.G.code(D, R, S, T, E),
        audit=digest(Path(__file__).read_bytes()),
    )

    def validate(arrays, n):
        if (
            set(arrays) != {"events"}
            or arrays["events"].dtype != np.uint8
            or arrays["events"].shape != (n, len(EVENTS))
            or arrays["events"].max() > len(T.CASES)
        ):
            raise ValueError("invalid surface audit summary")

    return Archive(folder / part, recipe, validate)


def run(args):
    inputs = T.Inputs.load(args.model, args.pilot)
    groups = {}
    times = []
    for part in T.G.TEST:
        central, identity = T.load(args.root, part, inputs, args.pilot)
        db = repository(args.output, part, identity, args.pilot)

        def clock_file(i):
            return db.folder / "timing" / f"{i:04d}.json"

        def generate(i):
            result, duration = evaluate(part, central[i], inputs, args.pilot)
            events = vector(result, central[i])
            path = clock_file(i)
            # Timings are incidental. On block resume retain the original
            # readings only when their deterministic measurement digest matches.
            if not args.verify and not path.exists():
                doc = dict(receipt=digest(canonical(result)), **duration)
                save(path, canonical(doc) + b"\n", False)
            return result, dict(events=events)

        if not args.summarize:
            db.publish(
                generate,
                verify=args.verify,
                progress=lambda n, t: print(
                    part, n, len(central), round(t, 1), flush=True
                ),
            )
        totals = np.zeros(len(EVENTS), dtype=np.int64)
        for previous, (record, arrays) in zip(central, db.read(), strict=True):
            expected = vector(record, previous)
            if not np.array_equal(expected, arrays["events"]):
                raise ValueError("wrong archived observation summary")
            totals += expected
            t = parse(clock_file(record["index"]).read_bytes())
            if t["receipt"] != digest(canonical(record)):
                raise ValueError("different timed input")
            timing.validate(t, previous)
            times.append(t)
        audit = db.inventory()[1]
        groups[part] = dict(
            starts=len(central),
            prior=identity,
            identity=audit,
            checks=sum(len(r["single"]) for r in central),
            windows=sum(len(r["sources"]) for r in central),
            **dict(zip(EVENTS, totals.tolist(), strict=True)),
        )
        print(part, groups[part])
    report = dict(
        format="surface-runtime-equality-v1",
        scope="synthetic",
        approval=False,
        pilot=args.pilot,
        model=inputs.model_sha256,
        groups=groups,
    )
    verifying = args.verify or args.summarize
    checksum = save(args.output / "equality.json", canonical(report) + b"\n", verifying)
    summary = timing.report(times, checksum)
    print(checksum)
    print(save(args.output / "timing.json", canonical(summary) + b"\n", verifying))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--summarize",
        action="store_true",
        help="recheck saved equality and timings without new simulation",
    )
    args = p.parse_args()
    if args.verify and args.summarize:
        p.error("choose either full recomputation or ledger summary")
    cv.setNumThreads(1)
    run(args)


if __name__ == "__main__":
    main()
