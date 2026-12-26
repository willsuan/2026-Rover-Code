"""A frozen comparison using one physical release and multiple synchronized readings."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import cv2 as cv
import numpy as np

from optical_release import trial as O, instrument as I, score as S
from release_reference import observer as A, fixture as source
from release_mixture import trial as prior
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from witness_layout import trial as W

from . import tracking as J, fixture as F, reader as R

START = 1297100000
PILOT = 1297120000
SIZES = dict(matched=144, appearance=96, negative=72)
RAW = "raw"


def scene(part, i, pilot):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(O.T.fixture(part, i, pilot), seed=seed)


def clock(times):
    if len(times) != 5 or any(not 8 <= b - a <= 40 for a, b in zip(times, times[1:])):
        raise ValueError("five synchronous samples required")
    return dict(
        epoch=1,
        now_ms=times[-1],
        frames=[[dict(ms=t, error_ms=0) for t in times] for _ in range(2)],
    )


def sensor(cameras, exposure):
    return dict(
        transforms=digest(canonical(cameras)),
        depth=digest(exposure.depth.astype("<f4", copy=False).tobytes()),
        auxiliary=[digest(v.tobytes()) for v in exposure.images],
    )


def residual(observed):
    return {
        k: [
            F.discrepancy(k, A.M.Change(**frame["change"]))
            for frame in current["original"]["frames"]
        ]
        if current["original"]
        else []
        for k, current in observed.items()
    }


def evaluate(part, i, b, pilot, profile, centers, *, collect=False):
    item = scene(part, i, pilot)
    plan, choice, views = O.approach(item, b)
    receipt = digest(canonical(plan))
    payload = None
    observed = {}
    sources = {}
    corners = None
    read = None
    if choice and item.label == "pick":
        run, request = F.launch(item, choice)
        obs = prior.follow(run, item.seed)
        eyes = views[0]["cameras"]
        cameras = source.reported(eyes, None, item.seed, "nominal")
        z = None
        if len(obs.window) == I.WINDOW:
            exposures, corners = F.render(item, run, obs, eyes, centers)
            z = exposures["nominal"].depth
            slides = O.gripper(run.result.get("trace", ()), obs)
            samples = F.readings(run, obs, item.seed)
            times = clock(obs.timestamps())
            readers = {
                k: R.Window(
                    cameras,
                    e.depth,
                    slides,
                    e.images,
                    plan["marker_mm"],
                    profile,
                    centers,
                    times,
                )
                for k, e in exposures.items()
            }
            for key in F.CASES:
                exposure = F.view(key)
                packet = F.report(samples, request, item.seed, key)
                observed[key] = readers[exposure].evaluate(packet)
            sources = {k: sensor(cameras, e) for k, e in exposures.items()}
            if collect:
                payload = (item, choice, run, obs, cameras, exposures)
    # The same observations and decisions are now fixed for every control.
    # Score only afterward, with the hidden pose, contacts and lens movement.
    seal = digest(canonical([observed, sources]))
    if choice and item.label == "pick":
        read = O.measure(
            run,
            obs,
            cameras,
            z,
            obs.force_n is not None and prior.magnitude(item.seed) > 0,
        )
        prior.label(item, choice, run, obs, read, plan["marker_mm"])
    return dict(
        index=i,
        scene=asdict(item),
        plan=plan,
        receipt=receipt,
        seal=seal,
        sources=sources,
        observed=observed,
        projection_max_px=corners,
        residual_mm=residual(observed),
        measurements={RAW: read},
    ), payload


def verdict(row, key, method):
    if not row["observed"]:
        return A.withheld("no_capture" if row["plan"]["command"] else "grip_hold")
    return row["observed"][key]["methods"][method]


def check_read(row, read, profile):
    sources = row["sources"]
    if (
        set(sources) != set(F.RENDERED)
        or row["projection_max_px"] is None
        or not 0 <= row["projection_max_px"] <= 1e-8
        or any(sources[k]["transforms"] != read["calibration"] for k in sources)
        or any(
            (sources[k]["depth"] != read["depth"]) != (k == "moved") for k in sources
        )
        or any(len(v["auxiliary"]) != 2 for v in sources.values())
    ):
        raise ValueError("different displacement comparison")
    observed = row["observed"]
    telemetry = observed["nominal"]["feedback"]
    control = telemetry["request"]
    samples = telemetry["samples"]
    times = clock(read["timestamps"])
    if [v["ms"] for v in samples] != read["timestamps"]:
        raise ValueError("changed encoder acquisition times")
    selected = {}
    for k, v in observed.items():
        feedback = v["feedback"]
        if F.report(samples, control, row["scene"]["seed"], k) != feedback:
            raise ValueError("changed servo intervention")
        q, diagnostics = J.check(feedback, times, profile.arm)
        original = v["original"]
        if (
            (original is None) != (q is None)
            or diagnostics != v["diagnostics"]
            or v["methods"]
            != J.apply(original["decision"] if original else None, diagnostics)
        ):
            raise ValueError("changed servo veto")
        if original is None:
            continue
        identity = F.view(k), tuple(q)
        if selected.setdefault(identity, original) != original:
            raise ValueError("same measured joints and image gave a different baseline")
        d = original["decision"]
        if original["jaw"] != read["jaw"] or (
            d["reason"] != "accepted" and d["state"] != "withheld"
        ):
            raise ValueError("different independent reference")
        if d["reason"] == "accepted":
            frame = original["frames"][d["frame"]]
            optical = O.D.classify(
                frame["pose"], row["plan"]["marker_mm"], frame["optical_radius_mm"]
            )
            if (
                frame["arm"]["reason"] != "consistent"
                or S.require_jaw(optical, read["jaw"]) != d["state"]
                or frame["optical_radius_mm"] != d["radius_mm"]
            ):
                raise ValueError("inconsistent reference approval")
            if (
                F.view(k) == "nominal"
                and A.M.Change(**frame["change"]).distance() == 0
                and frame["pose"] != read["view"]["estimates"]["paired"]
            ):
                raise ValueError("inconsistent nominal localization")


def vector(row, part, pilot, profile):
    item = scene(part, row["index"], pilot)
    plan = row["plan"]
    proposed = plan["command"] is not None
    read = row["measurements"][RAW]
    captured = bool(read and read["view"])
    observed = row["observed"]
    if (
        row["scene"] != asdict(item)
        or row["receipt"] != digest(canonical(plan))
        or plan["marker_mm"] != O.marker(item.seed).tolist()
        or proposed != plan["grip"]["proposed"]
        or (plan["selection"] is not None) != proposed
        or (read is not None) != (proposed and item.label == "pick")
        or row["seal"] != digest(canonical([observed, row["sources"]]))
        or set(observed) != (set(F.CASES) if captured else set())
        or bool(row["sources"]) != captured
        or (row["projection_max_px"] is not None) != captured
        or row["residual_mm"] != residual(observed)
    ):
        raise ValueError("changed held-servo ledger")
    if read:
        O.validate_sensor(read, plan["marker_mm"])
        continued = (
            read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"] is not None)
        )
        if read["force_n"] != (prior.force(item.seed) if continued else None) or read[
            "applied"
        ] != (continued and prior.magnitude(item.seed) > 0):
            raise ValueError("different physical release")
    if captured:
        check_read(row, read, profile)
    flags = O.events(row, RAW)
    states = [
        [S.STATES.index(verdict(row, k, m)["state"]) for m in J.METHODS]
        for k in F.CASES
    ]
    return dict(
        events=np.array([flags[k] for k in O.EVENTS], np.uint8),
        states=np.array(states, np.uint8),
    )


def repository(folder, part, b, pilot):
    def validate(arrays, n):
        x, y = arrays["states"], arrays["events"]
        if (
            set(arrays) != {"states", "events"}
            or x.dtype != np.uint8
            or x.shape != (n, len(F.CASES), len(J.METHODS))
            or x.max() >= len(S.STATES)
            or y.dtype != np.uint8
            or y.shape != (n, len(O.EVENTS))
            or y.max() > 1
        ):
            raise ValueError("invalid servo ledger arrays")

    recipe = dict(
        format="held-servo-study-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        part=part,
        chunk=3 if pilot else 6,
        cases=list(F.CASES),
        methods=list(J.METHODS),
        states=list(S.STATES),
        events=list(O.EVENTS),
        layout=W.LAYOUT,
        previous=W.repository(folder, part, b, pilot, W.LAYOUT).key,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (F, J, R, R.W, W, I)
        },
    )
    return Archive(folder / part, recipe, validate)


def load(folder, part, b, pilot, profile):
    archive = repository(folder, part, b, pilot)
    rows = []
    for i, (row, arrays) in enumerate(archive.read()):
        expected = vector(row, part, pilot, profile)
        if row["index"] != i or any(
            not np.array_equal(v, expected[k]) for k, v in arrays.items()
        ):
            raise ValueError("changed held-servo outcomes")
        rows.append(row)
    return rows, archive.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    O.arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = O.E.Readers.load()
    profile = A.Profile.issued()
    centers = W.layouts()[0]["relocated"]

    def generate(i):
        row, _ = evaluate(part, i, b, a.pilot, profile, centers)
        return row, vector(row, part, a.pilot, profile)

    for part in a.parts:
        archive = repository(a.root, part, b, a.pilot)
        key = archive.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, archive.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, current = load(a.root, part, b, a.pilot, profile)
        if key != current:
            raise ValueError("changed servo archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
