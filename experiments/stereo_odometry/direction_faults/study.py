"""Seal paired direction forecasts on unchanged camera outputs. Never use a position fix."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import argparse

import numpy as np

from rover_replay.records import canonical, digest, parse
from ..centres import recording
from ..exposure_transfer import capture, faults
from ..path_fit import study as camera
from ..sky import observations, methods, study as original
from ..trails import record, timing
from . import arrivals

CAMERAS = ("factory", "scalar", "response", "learned")
ARCHIVED = {
    12: "02044d1985a1c61f9c949eae77b4fcca2ba172c69570a1cb2249ebafcaa4cc7b",
    20: "f212f978eb36d31fbcd06a219b45f3aad2c6d3fb2983282950b791516abf6e60",
}


def sources():
    return dict(
        delivery=digest(Path(arrivals.__file__).read_bytes()),
        study=digest(Path(__file__).read_bytes()),
        direction=original.sources(),
    )


def cases():
    for n in recording.EVALUATION:
        for view in faults.VIEWS:
            for calibration in CAMERAS:
                for fault in arrivals.SCENARIOS:
                    yield n, view, calibration, fault


def filename(n, view, calibration, fault):
    return f"{n:02d}-{view}-{calibration}-{fault}.json"


def session(base, rows):
    """These specific visual streams were locked as complete before this study."""
    if (
        base.break_reason is not None
        or base.intervals != base.span
        or len(rows) != len(base.stamps)
        or not rows
        or rows[0]["accepted"]
        or any(not r["accepted"] for r in rows[1:])
    ):
        raise ValueError("missing camera increment")
    if tuple(r["stamp_us"] for r in rows) != base.stamps:
        raise ValueError("unpaired exposure timestamps")
    turns = tuple(np.asarray(r["transform"], float) for r in rows[1:])
    for transform in turns:
        transform.flags.writeable = False
    return replace(base, turns=turns, inputs=digest(canonical(rows)))


def control(base, reference, archive):
    if not np.array_equal(base.turns, reference.turns):
        raise ValueError("original reduced motion changed")
    previous = methods.run(base, "clean", arrivals.READERS)
    expected = previous["forecasts"]
    if archive is not None:
        data = (archive / f"{base.section:02d}-reduced-clean.json").read_bytes()
        if digest(data) != ARCHIVED[base.section]:
            raise ValueError("different archived control")
        item = parse(data)
        if (
            item["events"] != previous["events"]
            or item["camera"] != base.inputs
            or any(
                canonical(item["forecasts"][k]) != canonical(v)
                for k, v in expected.items()
            )
        ):
            raise ValueError("historical direction estimate changed")
    return digest(canonical(expected))


def collect(root, prior, reduced, fit, folder, expected, *, archive=None, verify=False):
    lock, histories, source = camera.gather(
        root, prior, fit, "eval", expected, verify=True
    )
    chosen = lock["selection"]["primary"]
    context = dict(fit=expected, source=source, choice=chosen, code=sources())
    base = {
        n: observations.open_session(root, reduced, record.route(n), "reduced")
        for n in recording.EVALUATION
    }
    controls = {
        str(n): control(b, session(b, histories[n, "original"]["factory"]), archive)
        for n, b in base.items()
    }
    records = {}
    sensors = {}
    visual = {}
    for case in cases():
        n, view, mode, fault = case
        if fault == "clean":
            print(n, view, mode, flush=True)
        family = chosen if mode == "learned" else mode
        trial = session(base[n], histories[n, view][family])
        path = folder / filename(*case)
        identity = dict(
            context=context,
            case=list(case),
            camera=trial.inputs,
            interval_count=trial.intervals,
            initial=digest(canonical(trial.initial.tolist())),
        )
        if not verify and path.exists():
            data = path.read_bytes()
            stored = parse(data)
            if canonical(stored) != data or stored["identity"] != identity:
                raise ValueError("changed inputs during resume")
            payload = stored["result"]
            if digest(canonical(payload)) != stored["digest"]:
                raise ValueError("changed saved forecast")
            key = digest(data)
        else:
            payload = arrivals.evaluate(trial, fault)
            key = capture.write(
                path,
                dict(
                    identity=identity, result=payload, digest=digest(canonical(payload))
                ),
                verify,
            )
        estimates = payload["estimates"]
        if (view, mode, fault) == ("original", "factory", "clean"):
            if digest(canonical(estimates)) != controls[str(n)]:
                raise ValueError("did not reproduce the previous clean estimates")
        events = digest(
            canonical({k: payload[k] for k in ("events", "edits", "received")})
        )
        if sensors.setdefault((n, fault), events) != events:
            raise ValueError("different directions delivered across camera variants")
        vision = digest(canonical(estimates["vision"]))
        if visual.setdefault((n, view, mode), vision) != vision:
            raise ValueError("camera changed during a direction intervention")
        records[path.name] = key
    return capture.write(
        folder / "manifest.json",
        dict(
            format="direction-stress-1",
            context=context,
            controls=controls,
            archived=archive is not None,
            files=records,
        ),
        verify,
    )


def load(folder, manifest, case):
    path = folder / filename(*case)
    data = path.read_bytes()
    if digest(data) != manifest["files"][path.name]:
        raise ValueError("changed predictions")
    record = parse(data)
    if (
        record["identity"]["context"] != manifest["context"]
        or record["identity"]["case"] != list(case)
        or record["digest"] != digest(canonical(record["result"]))
    ):
        raise ValueError("different trial")
    return record


def inspect(folder, expected):
    raw = (folder / "manifest.json").read_bytes()
    manifest = parse(raw)
    if (
        canonical(manifest) != raw
        or manifest["format"] != "direction-stress-1"
        or digest(raw) != expected
        or manifest["context"]["code"] != sources()
        or set(manifest["files"]) != {filename(*c) for c in cases()}
    ):
        raise ValueError("incomplete or different direction comparison")
    for case in cases():
        load(folder, manifest, case)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "reduced", "fit", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True, help="SHA-256 of the previous path fit")
    p.add_argument(
        "--archive", type=Path, help="optional earlier development directory"
    )
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    print(collect(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
