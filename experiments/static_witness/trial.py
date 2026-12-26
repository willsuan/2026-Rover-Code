"""Measure a pair of alternative registrations after one frozen physical transfer."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release import trial as O, score as reporting
from release_reference import fixture as survey, observer as B
from rover_replay.records import canonical, digest
from servo_witness import fixture as F, reader as L, tracking as J, trial as S
from study_io.blocks import Archive
from table_witness.measure import Change

from . import evidence as E, rank as R, reader as Y, source as G, single

CASES = (
    "nominal",
    "moved",
    "coupled",
    "common",
    "small_common",
    "missing_nominal",
    "missing_moved",
    "missing_common",
    "moving_moved",
    "moving_common",
)
MOVING = ("moving_moved", "moving_common")
EXPOSURES = (*F.RENDERED, *MOVING)


@dataclass(frozen=True)
class Inputs:
    prior: object
    profile: object
    centers: tuple
    models: dict
    model_sha256: str

    @classmethod
    def load(cls, path, pilot):
        models, identity = Y.load_model(path, pilot)
        return cls(
            O.E.Readers.load(),
            B.Profile.issued(),
            S.W.layouts()[0]["relocated"],
            models,
            identity,
        )


def mode(key):
    if key not in CASES:
        raise ValueError("unknown static-depth intervention")
    return key.removeprefix("missing_").removeprefix("moving_")


def exposure(key):
    if key in MOVING:
        return key
    if key == "small_common":
        return "small"
    return F.view(mode(key))


def report(samples, request, seed, key):
    if key == "small_common":
        packet = F.report(samples, request, seed, "small")
        if packet["request"] is not None:
            packet["request"]["yaw_rad"] += F.SMALL
        return packet
    return F.report(samples, request, seed, mode(key))


def observations(item, run, obs, views, request, plan, inputs):
    eyes = views[0]["cameras"]
    cameras = survey.reported(eyes, None, item.seed, "nominal")
    slides = O.gripper(run.result.get("trace", ()), obs)
    frames, error = F.render(item, run, obs, eyes, inputs.centers)
    for key in MOVING:
        extra = G.relocate(
            item, run.sim, obs, eyes, inputs.centers, mode(key) == "moved"
        )
        frames[key] = extra.exposure
    evidence = {}
    windows = {}
    clouds = {}
    clock = S.clock(obs.timestamps())
    for name, e in frames.items():
        windows[name] = L.Window(
            cameras,
            e.depth,
            slides,
            e.images,
            plan["marker_mm"],
            inputs.profile,
            inputs.centers,
            clock,
        )
        clouds[name] = E.clouds(cameras, e.depth, 5)
    history = G.before_cloud(views)
    samples = F.readings(run, obs, item.seed)
    for name in CASES:
        stream = exposure(name)
        packet = report(samples, request, item.seed, name)
        reading = windows[stream].evaluate(packet)
        before = None if name.startswith("missing_") else history
        evidence[name] = Y.observe(reading, before, clouds[stream], inputs.models)
    # Independently repeat the primary decision, this time withholding
    # before localization. Check the full retained observation, not just a
    # class label. Never send this additional evidence to the prior reviewer.
    fast = {}
    bank = single.rotation.Bank.build(cache=False)
    for name, result in evidence.items():
        previous = None if name.startswith("missing_") else (eyes, views[2])
        decision = single.assess(
            previous,
            windows[exposure(name)],
            result["reference"]["feedback"],
            inputs.models,
            bank,
        )
        single.verify(decision, result)
        fast[name] = digest(canonical(decision))
    sources = {k: S.sensor(cameras, v) for k, v in frames.items()}
    sources["before"] = G.fingerprint(views[2])
    return evidence, sources, error, cameras, frames, fast


def change(result, method):
    answer = result["methods"][method]
    if answer["reason"] != "accepted":
        return None
    frame = result["reference"]["original"]["frames"][answer["frame"]]
    return Change(**frame["change"])


def residual(observed):
    out = {}
    for key, value in observed.items():
        accepted = change(value, "independent")
        out[key] = F.discrepancy(mode(key), accepted) if accepted is not None else None
    return out


def evaluate(part, index, inputs, pilot, *, collect=False):
    if part not in G.TEST:
        raise ValueError("expected held request")
    item = G.scene(part, index, pilot)
    plan, choice, views = O.approach(item, inputs.prior)
    read = None
    observed = {}
    sources = {}
    corners = None
    payload = None
    fast = {}
    if choice and item.label == "pick":
        run, request = F.launch(item, choice)
        obs = G.prior.follow(run, item.seed)
        cameras = survey.reported(views[0]["cameras"], None, item.seed, "nominal")
        z = None
        if len(obs.window) == 5:
            observed, sources, corners, cameras, frames, fast = observations(
                item, run, obs, views, request, plan, inputs
            )
            z = frames["nominal"].depth
            if collect:
                payload = (item, choice, run, obs, cameras, frames)
    # Lock the complete blinded decision record before scoring placement,
    # lens error, obstacle membership and the actual physical transfer.
    lock = digest(canonical([observed, sources]))
    if choice and item.label == "pick":
        read = O.measure(
            run,
            obs,
            cameras,
            z,
            obs.force_n is not None and G.prior.magnitude(item.seed) > 0,
        )
        G.prior.label(item, choice, run, obs, read, plan["marker_mm"])
    return dict(
        index=index,
        scene=asdict(item),
        obstacles=len(item.obstacles()),
        plan=plan,
        receipt=digest(canonical(plan)),
        seal=lock,
        sources=sources,
        single=fast,
        observed=observed,
        projection_max_px=corners,
        residual_mm=residual(observed),
        measurements={S.RAW: read},
    ), payload


def verdict(row, key, method):
    if not row["observed"]:
        return B.withheld("no_capture" if row["plan"]["command"] else "grip_hold")
    return row["observed"][key]["methods"][method]


def check_captures(row, read, inputs):
    sources = row["sources"]
    if (
        set(sources) != {*EXPOSURES, "before"}
        or not 0 <= row["projection_max_px"] <= 1e-8
        or any(sources[k]["transforms"] != read["calibration"] for k in EXPOSURES)
        or any(
            (sources[k]["depth"] != read["depth"]) != (k == "moved") for k in F.RENDERED
        )
    ):
        raise ValueError("different image comparison")
    observed = row["observed"]
    initial = observed["nominal"]["reference"]["feedback"]
    samples = initial["samples"]
    clock = S.clock(read["timestamps"])
    if [v["ms"] for v in samples] != read["timestamps"]:
        raise ValueError("different timestamp history")
    cache = {}
    for k, result in observed.items():
        record = result["reference"]
        expected = report(samples, initial["request"], row["scene"]["seed"], k)
        q, diagnostics = J.check(expected, clock, inputs.profile.arm)
        reviewed = record["original"]
        if (
            record["feedback"] != expected
            or record["diagnostics"] != diagnostics
            or (reviewed is None) != (q is None)
            or record["methods"]
            != J.apply(reviewed["decision"] if reviewed else None, diagnostics)
        ):
            raise ValueError("different servo observations")
        if reviewed:
            signature = exposure(k), tuple(q)
            if (
                cache.setdefault(signature, reviewed) != reviewed
                or reviewed["jaw"] != read["jaw"]
            ):
                raise ValueError("same inputs gave a different optical result")
            answer = reviewed["decision"]
            if answer["reason"] == "accepted":
                frame = reviewed["frames"][answer["frame"]]
                marker = row["plan"]["marker_mm"]
                radius = frame["optical_radius_mm"]
                pose = frame["pose"]
                optical = O.D.classify(pose, marker, radius)
                if (
                    frame["arm"]["reason"] != "consistent"
                    or reporting.require_jaw(optical, read["jaw"]) != answer["state"]
                    or radius != answer["radius_mm"]
                    or frame["distance_mm"]
                    != (O.D.distance(pose, marker) if pose is not None else None)
                ):
                    raise ValueError("inconsistent independent result")
        proposed = change(result, "history")
        data = result["evidence"]
        if (
            (proposed is None) != (data is None)
            or data is not None
            and (
                data["correction_mm"] != proposed.distance()
                or data["correction_mm"] > E.IGNORE_MM
                and (data["before"] is None) != k.startswith("missing_")
            )
        ):
            raise ValueError("unmatched proposed correction")
        if result != dict(
            reference=record,
            evidence=data,
            **R.decide(record["methods"], data, inputs.models),
        ):
            raise ValueError("changed static-depth decision")
        if k in MOVING and not row["obstacles"]:
            original = mode(k)
            if (
                sources[k] != sources[exposure(original)]
                or result != observed[original]
            ):
                raise ValueError("moving an absent landmark changed a reading")


def vector(row, part, pilot, inputs):
    item = G.scene(part, row["index"], pilot)
    plan = row["plan"]
    read = row["measurements"][S.RAW]
    proposed = plan["command"] is not None
    captured = bool(read and read["view"])
    observed = row["observed"]
    if (
        row["scene"] != asdict(item)
        or row["obstacles"] != len(item.obstacles())
        or row["receipt"] != digest(canonical(plan))
        or plan["marker_mm"] != O.marker(item.seed).tolist()
        or proposed != plan["grip"]["proposed"]
        or (plan["selection"] is not None) != proposed
        or (read is not None) != (proposed and item.label == "pick")
        or row["seal"] != digest(canonical([observed, row["sources"]]))
        or set(observed) != (set(CASES) if captured else set())
        or bool(row["sources"]) != captured
        or (row["projection_max_px"] is not None) != captured
        or row["residual_mm"] != residual(observed)
        or row["single"]
        != {
            key: digest(canonical(single.expected(record)))
            for key, record in observed.items()
        }
    ):
        raise ValueError("changed static-depth ledger")
    if read:
        O.validate_sensor(read, plan["marker_mm"])
        continued = (
            read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"] is not None)
        )
        if read["force_n"] != (G.prior.force(item.seed) if continued else None) or read[
            "applied"
        ] != (continued and G.prior.magnitude(item.seed) > 0):
            raise ValueError("different post-release intervention")
    if captured:
        check_captures(row, read, inputs)
    events = O.events(row, S.RAW)
    states = [
        [reporting.STATES.index(verdict(row, key, m)["state"]) for m in R.METHODS]
        for key in CASES
    ]
    return dict(
        events=np.array([events[k] for k in O.EVENTS], np.uint8),
        states=np.array(states, np.uint8),
    )


def repository(folder, part, inputs, pilot):
    recipe = G.recipe(folder, inputs.prior, part, pilot)

    def validate(arrays, n):
        x, y = arrays["states"], arrays["events"]
        if (
            set(arrays) != {"states", "events"}
            or x.dtype != np.uint8
            or y.dtype != np.uint8
            or x.shape != (n, len(CASES), len(R.METHODS))
            or x.max() >= len(reporting.STATES)
            or y.shape != (n, len(O.EVENTS))
            or y.max() > 1
        ):
            raise ValueError("invalid static observation summary")

    descriptor = dict(
        recipe,
        format="static-depth-study-v1",
        model=inputs.model_sha256,
        methods=list(R.METHODS),
        cases=list(CASES),
        events=list(O.EVENTS),
        states=list(reporting.STATES),
        reader=digest(Path(Y.__file__).read_bytes()),
        single=digest(Path(single.__file__).read_bytes()),
        trial=digest(Path(__file__).read_bytes()),
    )
    return Archive(folder / part, descriptor, validate)


def load(folder, part, inputs, pilot):
    archive = repository(folder, part, inputs, pilot)
    rows = []
    for i, (row, arrays) in enumerate(archive.read()):
        expected = vector(row, part, pilot, inputs)
        if row["index"] != i or any(
            not np.array_equal(v, expected[k]) for k, v in arrays.items()
        ):
            raise ValueError("changed static observation outcome")
        rows.append(row)
    return rows, archive.inventory()[1]


def arguments(parser):
    O.arguments(parser)
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).with_name("model.json")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=G.TEST)
    a = p.parse_args()
    cv.setNumThreads(1)
    inputs = Inputs.load(a.model, a.pilot)

    def generate(i):
        row, _ = evaluate(part, i, inputs, a.pilot)
        return row, vector(row, part, a.pilot, inputs)

    for part in a.parts:
        db = repository(a.root, part, inputs, a.pilot)
        key = db.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, db.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, identity = load(a.root, part, inputs, a.pilot)
        if key != identity:
            raise ValueError("changed test result")
        print(part, len(rows), identity)


if __name__ == "__main__":
    main()
