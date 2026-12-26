"""Seal each new angular measurement against the previous raw camera and Joint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from ..centres import recording, study as previous
from ..distant import angles, observations, study as earlier
from ..exposure_transfer import capture, reader
from ..trails import record, timing
from . import matching, stream


def sources():
    import _stereo_bearing as native

    return dict(
        capture=digest(Path(__file__).read_bytes()),
        native=digest(Path(native.__file__).read_bytes()),
        cpp=digest(Path(__file__).with_name("bearing.cpp").read_bytes()),
        matching=digest(Path(matching.__file__).read_bytes()),
        stream=digest(Path(stream.__file__).read_bytes()),
        previous=earlier.sources(),
    )


def run(frames, baseline, methods):
    prepare = reader.Conditioner("adaptive")
    process = stream.Window(methods)
    received = hashlib.sha256()
    reports = []
    for row, state, (number, stamp, pair) in zip(
        baseline["observations"], baseline["states"], frames, strict=True
    ):
        for image in (pair.left, pair.right):
            received.update(memoryview(image))
        view, actual = prepare.prepare(pair)
        if actual != state or row["frame"] != number or row["stamp_us"] != stamp:
            raise ValueError("exposure or clock differs from reference")
        delta = np.asarray(row["transform"], float) if row["accepted"] else None
        result = process.step(stamp, view, delta)
        if result:
            reports.append(
                dict(
                    end=process.index,
                    methods={k: x.summary() for k, x in result.items()},
                )
            )
    if received.hexdigest() != baseline["received"]:
        raise ValueError("received different pixels")
    return reports


def check(rows, reports, methods):
    latest = {k: 0 for k in methods}
    recent = []
    for (a, b, _), event in zip(observations.intervals(rows), reports, strict=True):
        if event["end"] != b or set(event["methods"]) != set(methods):
            raise ValueError("incorrect angular opportunity")
        if recent and recent[-1][1] != a:
            recent = []
        recent.append((a, b))
        recent = recent[-3:]
        for name, item in event["methods"].items():
            start = [x["start"] for x in item["attempts"]]
            if (
                not start
                or start != sorted(set(start))
                or start[0] < latest[name]
                or b - start[0] > observations.LIMIT
                or not set(start).issubset({old for old, _ in recent})
                or (name != "bridge" and start != [a])
            ):
                raise ValueError("overlapping or invalid retry history")
            applied = item["omega"] is not None
            accepted = ("accepted", "limited")
            if (
                item["reason"] != item["attempts"][-1]["reason"]
                or applied != (item["reason"] in accepted)
                or any(x["reason"] in accepted for x in item["attempts"][:-1])
                or (not applied and start[-1] != a)
            ):
                raise ValueError("changed retry outcome")
            if applied:
                latest[name] = b


def update(item):
    w = item["omega"]
    return angles.Update(item["reason"], None if w is None else np.asarray(w, float))


def forecast(history, reports, methods):
    rows = history["stock"]
    check(rows, reports, methods)
    variants = dict(stock=rows, joint=history["joint"])
    diagnostics = {}
    for k in methods:
        changes = [(x["end"], update(x["methods"][k])) for x in reports]
        outputs, stats = angles.apply(rows, changes, 1.0)
        previous.validate(outputs)
        variants[k] = outputs
        attempts = [x["methods"][k]["attempts"] for x in reports]
        starts = list(observations.intervals(rows))
        stats["extra_attempts"] = sum(len(x) - 1 for x in attempts)
        stats["bridges"] = sum(
            event["omega"] is not None and event["attempts"][-1]["start"] < a
            for (a, _, _), row in zip(starts, reports, strict=True)
            for event in [row["methods"][k]]
        )
        for field in ("seeds", "temporal", "consistent", "retained"):
            stats[field] = sum(x[-1][field] for x in attempts)
        diagnostics[k] = stats
    return variants, diagnostics


def choices(folder, split, selection):
    if split == "dev" and selection is None:
        return stream.METHODS
    if split != "eval" or not selection:
        raise ValueError("expected frozen light selection")
    data = (folder / "choice.json").read_bytes()
    obj = parse(data)
    if (
        digest(data) != selection
        or canonical(obj) != data
        or obj["format"] != "light-choice-1"
        or obj["capture"] != sources()
        or obj["forecasts"] != digest((folder / "dev.json").read_bytes())
        or obj["decision"]["primary"] not in stream.METHODS
    ):
        raise ValueError("different light model")
    return (obj["decision"]["primary"],)


def gather(
    root,
    prior,
    bearings,
    folder,
    split,
    *,
    choice,
    selection=None,
    acquire=False,
    verify=False,
):
    methods = choices(folder, split, selection)
    fixed = earlier.frozen(bearings, choice)
    if fixed["selection"]["primary"] != "joint":
        raise ValueError("previous model is not Joint")
    _, history, key = earlier.gather(
        root, prior, bearings, split, choice if split == "eval" else None, verify=True
    )
    context = dict(
        split=split,
        previous=key,
        choice=choice,
        selection=selection,
        methods=list(methods),
        code=sources(),
    )
    receipts = {}
    streams = {}
    for case, old in history.items():
        n, v = case
        baseline, ids = recording.reference(root, prior, n, v)
        if baseline["observations"] != old["stock"]:
            raise ValueError("unpaired prior camera")
        identity = dict(case=[n, v], source=ids["exposures"], context=context)
        file = folder / f"{n:02d}-{v}.json"
        if acquire and (verify or not file.exists()):
            frames = capture.receive(record.route(n).frames(root), n, v)
            reports = run(frames, baseline, methods)
            check(old["stock"], reports, methods)
            capture.write(
                file,
                dict(
                    identity=identity,
                    reports=reports,
                    digest=digest(canonical(reports)),
                ),
                verify,
            )
            print(n, v, len(reports), flush=True)
        raw = file.read_bytes()
        entry = parse(raw)
        if (
            canonical(entry) != raw
            or entry["identity"] != identity
            or entry["digest"] != digest(canonical(entry["reports"]))
        ):
            raise ValueError("different angular observations")
        variants, stats = forecast(old, entry["reports"], methods)
        streams[case] = (variants, entry["reports"])
        receipts[file.name] = dict(
            digest=digest(raw),
            forecasts={k: digest(canonical(x)) for k, x in variants.items()},
            updates=stats,
        )
    key = capture.write(
        folder / f"{split}.json",
        dict(format="light-camera-1", context=context, receipts=receipts),
        verify or not acquire,
    )
    return streams, key


def arguments(p):
    for name in ("root", "prior", "bearings", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "eval"))
    p.add_argument("--choice", required=True)
    p.add_argument("--selection")
    p.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    timing.preflight()
    print(gather(**vars(p.parse_args()), acquire=True)[1])


if __name__ == "__main__":
    main()
