"""Replay sealed camera changes and tilt packets. Preserve earlier direction controls."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import attitude, aiding
from ..centres import recording
from ..direction_faults import arrivals, study as baseline
from ..distant import study as distant
from ..exposure_transfer import capture, faults
from ..path_fit import model
from ..sky import methods, observations
from ..trails import record, timing
from . import calibration, drift, observer, validation

CAMERAS = ("scalar", "distant")
EXTRA = ("no_tilt", "plus", "minus")
SCENARIOS = (*arrivals.SCENARIOS, *EXTRA)
FULL = ("clean", "no_vectors", "no_tilt")
FOCUS = ("steady", "clock", "constant", "both", "history", "responsive")
ALL = (*calibration.models(0, 0.0), *drift.NAMES)


def cases():
    return product(recording.EVALUATION, faults.VIEWS, CAMERAS, SCENARIOS)


def names(fault):
    if fault not in SCENARIOS:
        raise ValueError("unknown tilt trial")
    return ALL if fault in FULL else FOCUS


def code():
    return dict(
        program=digest(Path(__file__).read_bytes()),
        validation=validation.sources(),
        previous=baseline.sources(),
        camera=distant.sources(),
    )


def cameras(root, prior, bearings, choice):
    lock, histories, key = distant.gather(
        root, prior, bearings, "eval", choice, verify=True
    )
    if lock["factor"] != calibration.SCALE or lock["selection"]["primary"] != "joint":
        raise ValueError("different camera choice")
    correction = model.Correction("scalar", calibration.SCALE)
    sessions = {}
    for n in recording.EVALUATION:
        route = record.route(n)
        stamps = tuple(route.times(root))
        initial = observations.launch(root, route.first)
        events = tuple(aiding.observations(root, stamps))
        size = len(stamps) - 1
        # Each full session receives a validated turn at every camera step.
        template = observations.Session(
            n, "adaptive", "", initial, stamps, (None,) * size, events, size, None
        )
        for v in faults.VIEWS:
            raw = histories[n, v]
            for camera, source in zip(CAMERAS, ("stock", "joint"), strict=True):
                rows = model.apply(correction, raw[source])
                sessions[n, v, camera] = baseline.session(template, rows)
    return sessions, key


def deliver(session, fault):
    if fault in arrivals.EXTRA:
        packet = arrivals.schedule(session, fault)
        return packet, packet.identity()
    if fault in methods.FAULTS:
        events, edits = methods.present(session, fault)
    elif fault in EXTRA:
        events = []
        edits = {}
        first = session.stamps[0]
        duration = session.stamps[-1] - first
        tilt = attitude.exp(
            observer.RIGHT * np.deg2rad(1.0 if fault == "plus" else -1.0)
        )
        for e in session.events:
            if e.source == "tilt":
                if fault == "no_tilt":
                    edits["omitted_tilt"] = edits.get("omitted_tilt", 0) + 1
                    continue
                if 3 * (e.time_us - first) >= duration:
                    edits["changed_tilt"] = edits.get("changed_tilt", 0) + 1
                    e = replace(
                        e, camera_vector=tuple(map(float, tilt @ e.camera_vector))
                    )
            events.append(e)
        events = tuple(events)
    else:
        raise ValueError("unknown direction delivery")
    message = digest(
        canonical(
            [
                dict(time_us=e.time_us, source=e.source, vector=list(e.camera_vector))
                for e in events
            ]
        )
    )
    packet = arrivals.schedule(replace(session, events=events), "clean")
    return replace(packet, edits=edits), message


def blind(session):
    """Repeat the frozen observer's round trip independent of any sensor update."""
    r = session.initial
    result = []
    for delta in session.turns:
        following = r @ delta[:3, :3]
        local = delta.copy()
        local[:3, :3] = r.T @ following
        result.append(local)
        r = following
    return methods.path(session.initial, result)


def predict(session, packet, method, models, *, timed=False):
    if method not in ALL:
        raise ValueError("unknown tilt estimator")
    changes = []
    transforms = []
    times = []
    before = perf_counter_ns()
    reader = (
        drift.Reader(session.stamps[0], session.initial, method)
        if method in drift.NAMES
        else observer.Reader(session.stamps[0], session.initial, models[method])
    )
    for i, (stamp, delta, samples) in enumerate(
        zip(session.stamps[1:], session.turns, packet.batches, strict=True)
    ):
        if timed and i:
            before = perf_counter_ns()
        step = reader.step(stamp, delta, samples)
        if timed:
            times.append(perf_counter_ns() - before)
        if not np.array_equal(delta[:3, 3], step[:3, 3]):
            raise ValueError("observer changed translation")
        transforms.append(step)
        changes.append(
            float(np.linalg.norm(attitude.log(step[:3, :3] @ delta[:3, :3].T)))
        )
    diagnostics = reader.diagnostics()
    entry = dict(
        path=methods.path(session.initial, transforms),
        updates=dict(maximum_rad=max(changes, default=0.0), total_rad=sum(changes)),
        **diagnostics,
    )
    return entry, times


def control(session, stored, delivery, events, value):
    old = stored["result"]
    identity = stored["identity"]
    if (
        old["edits"] != delivery.edits
        or old["received"] != delivery.counts()
        or old["events"] != events
        or identity["camera"] != session.inputs
        or identity["initial"] != digest(canonical(session.initial.tolist()))
    ):
        raise ValueError("prior direction inputs differ")
    previous = old["estimates"]["steady"]
    if canonical(previous) != canonical({k: value[k] for k in previous}):
        raise ValueError("historical Steady control changed")


def identity(case, context, session, delivery, events):
    return dict(
        context=context,
        case=list(case),
        camera=session.inputs,
        initial=digest(canonical(session.initial.tolist())),
        stamps=digest(canonical(list(session.stamps))),
        packets=delivery.identity(),
        edits=delivery.edits,
        received=delivery.counts(),
        observations=events,
        intervals=session.intervals,
    )


def path(folder, case):
    return folder / baseline.filename(*case)


def load(folder, case, expected=None):
    data = path(folder, case).read_bytes()
    key = digest(data)
    entry = parse(data)
    if (
        expected is not None
        and key != expected
        or canonical(entry) != data
        or entry["identity"]["case"] != list(case)
        or set(entry["results"]) != set(names(case[3]))
        or digest(canonical(entry["results"])) != entry["digest"]
    ):
        raise ValueError("changed tilt trial")
    return entry, key


def collect(
    root,
    prior,
    bearings,
    archive,
    folder,
    *,
    choice,
    control_key,
    selection,
    verify=False,
):
    fit, models = validation.frozen(folder, selection)
    if fit["choice"]["primary"] != "responsive" or fit["earlier"]["primary"] != "clock":
        raise ValueError("unexpected diagnostic candidates")
    previous = baseline.inspect(archive, control_key)
    sessions, camera_key = cameras(root, prior, bearings, choice)
    context = dict(
        code=code(),
        choice=choice,
        camera=camera_key,
        selection=selection,
        control=control_key,
        drift=fit["choice"],
        original=fit["earlier"],
    )
    receipts = {}
    sensors = {}
    for case in cases():
        n, v, camera, fault = case
        if fault == "clean":
            print(n, v, camera, flush=True)
        trial = sessions[n, v, camera]
        delivered, sequence = deliver(trial, fault)
        reference = identity(case, context, trial, delivered, sequence)
        if sensors.setdefault((n, fault), reference["packets"]) != reference["packets"]:
            raise ValueError("mismatched sensors across cameras")
        out = path(folder, case)
        if verify or not out.exists():
            outputs = {
                name: predict(trial, delivered, name, models)[0]
                for name in names(fault)
            }
            key = capture.write(
                out,
                dict(
                    identity=reference,
                    results=outputs,
                    digest=digest(canonical(outputs)),
                ),
                verify,
            )
        else:
            stored, key = load(folder, case)
            if stored["identity"] != reference:
                raise ValueError("unmatched resumed input")
            outputs = stored["results"]
        if camera == "scalar" and fault in arrivals.SCENARIOS:
            control(
                trial,
                baseline.load(archive, previous, case),
                delivered,
                sequence,
                outputs["steady"],
            )
        if fault in ("no_vectors", "no_tilt"):
            required = (
                blind(trial) if fault == "no_vectors" else outputs["steady"]["path"]
            )
            if any(
                not np.array_equal(row["path"], required) for row in outputs.values()
            ):
                raise ValueError("a missing tilt altered the reference")
        receipts[out.name] = key
    return capture.write(
        folder / "manifest.json",
        dict(format="tilt-forecasts-1", context=context, files=receipts),
        verify,
    )


def inspect(folder, expected):
    raw = (folder / "manifest.json").read_bytes()
    item = parse(raw)
    fit, _ = validation.frozen(folder, item["context"]["selection"])
    if (
        not expected
        or digest(raw) != expected
        or canonical(item) != raw
        or item["context"]["code"] != code()
        or item["format"] != "tilt-forecasts-1"
        or item["context"]["original"] != fit["earlier"]
        or item["context"]["drift"] != fit["choice"]
        or set(item["files"]) != {path(folder, case).name for case in cases()}
    ):
        raise ValueError("invalid tilt manifest")
    for case in cases():
        key = item["files"][path(folder, case).name]
        if digest(path(folder, case).read_bytes()) != key:
            raise ValueError("changed tilt forecasts")
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "bearings", "archive", "folder"):
        p.add_argument(name, type=Path)
    for name in ("choice", "control-key", "selection"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    print(collect(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
