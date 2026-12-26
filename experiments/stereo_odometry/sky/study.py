"""Seal all compass paths before scoring the connected prefixes against GPS."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import audit
from ..trails import record, measure, drift
from . import explore, methods, observations


DEV = (22, 20, 12, 4, 18)
CHECK = (21, 8)
TEST = {5: (12266, 14996), 11: (26634, 28568)}
PRIMARY = "reduced"
METHODS = ("reference", "reduced")
PREVIOUS = ("vision", "anchored")


def sources():
    folder = Path(__file__).parent
    files = (
        "study.py",
        "estimator.py",
        "methods.py",
        "explore.py",
        "observations.py",
        "sun.py",
        "../attitude.py",
        "../aiding.py",
        "../trails/drift.py",
        "../trails/measure.py",
        "../audit.py",
    )
    return {k: digest((folder / k).read_bytes()) for k in files}


def held(path):
    raw = path.read_bytes()
    d = parse(raw)
    if canonical(d) != raw or set(d) != {str(k) for k in TEST}:
        raise ValueError("wrong set of withheld routes")
    routes = {}
    for n, frames in TEST.items():
        key = d[str(n)]
        if (
            type(key) is not str
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("archive digest")
        routes[n] = record.source.Route(n, *frames, key)
    return routes


def collect(root, folder, route, method, verify):
    """Identical stereo readers on new route identities. No direction or survey data."""
    record.opencv.serial()
    values, _ = record.sequence(route.frames(root), record.devon.CAMERA, method)
    blob = canonical(
        dict(method=method, identity=record.identity(route), observations=values)
    )
    h = record.write(record.artifact(folder, route.number, method), blob, verify)
    _, check = record.load(folder, route, method)
    if check != h:
        raise ValueError("recorded stereo mismatch")
    return h


def score(x, gps, travel):
    estimates = np.asarray(x, float)
    if (
        estimates.shape != gps.shape
        or not np.isfinite(estimates).all()
        or np.any(estimates[0])
    ):
        raise ValueError("wrong position trace")
    errors = estimates - gps
    horizontal = np.linalg.norm(errors[:, :2], axis=1)
    chain = measure.Chain(estimates, np.zeros(len(gps), int))
    bearing = drift.direction(travel, gps, {"x": chain}, np.eye(3), 10)
    distance, terms = measure.lengths(gps, {"x": chain}, 10.0)
    stats = audit.stats(horizontal)
    return dict(
        horizontal_m=stats,
        rms_per_m=stats["rms"] / travel[-1] if travel[-1] > 0 else None,
        absolute_height_m=audit.stats(abs(errors[:, 2])),
        last=drift.components(estimates[-1], gps[-1]),
        bearing_deg=bearing["absolute_deg"]["x"],
        chord_error_m=audit.stats(abs(distance - terms["x"])),
    )


def replay(root, folder, out, route, camera, fault, verify, *, sweep=False):
    session = observations.open_session(root, folder, route, camera)
    result = methods.run(session, fault)
    if sweep:
        if route.number not in DEV or fault != "clean" or camera != PRIMARY:
            raise ValueError("extra selection controls are for development only")
        for name, path in explore.diagnostics(session):
            result["forecasts"][name] = dict(path=path)
    n = route.number
    blob = canonical(result)
    file = out / f"{n:02}-{camera}-{fault}.json"
    identity = record.write(file, blob, verify)
    if digest(file.read_bytes()) != identity:
        raise ValueError("changed direction output")
    return dict(id=identity, file=file)


def verify_blind(session, predictions):
    """Check every coordinate against an independent propagation without updates.

    The observers return R0.T @ (R0 @ dR). With rounded stereo inputs R0.T
    is not an exact inverse. Reproduce that round trip, without any sensor
    or estimator calls. Comparing only the RMS hid the source of this error.
    """
    a = session.initial
    increments = []
    for original in session.turns:
        current = a @ original[:3, :3]
        delta = original.copy()
        delta[:3, :3] = a.T @ current
        increments.append(delta)
        a = current
    direct = np.asarray(methods.path(session.initial, session.turns))
    reference = np.asarray(methods.path(session.initial, increments))
    if set(predictions) != set(methods.ALL):
        raise ValueError("missing blind control")
    for name, value in predictions.items():
        expected = direct if name == "vision" else reference
        if value["counts"] or not np.array_equal(value["path"], expected):
            raise ValueError("unexplained direction change during blindness")
    return float(np.linalg.norm(direct - reference, axis=1).max())


def compare(root, route, stored, *, folder=None):
    raw = stored["file"].read_bytes()
    if digest(raw) != stored["id"]:
        raise ValueError("changed historical output")
    doc = parse(raw)
    init, gps = route.reference(root)
    if doc["section"] != route.number or not np.allclose(
        init, doc["launch"], atol=1.0e-12, rtol=0
    ):
        raise ValueError("orientation convention")
    gps = gps[: doc["intervals"] + 1]
    travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(gps, axis=0), axis=1))]
    estimates = doc.pop("forecasts")
    if doc["perturbation"] == "no_vectors":
        session = observations.open_session(root, folder, route, doc["reader"])
        if session.inputs != doc["camera"]:
            raise ValueError("changed camera control")
        doc["round_trip_peak_m"] = verify_blind(session, estimates)
    result = {}
    for name, entry in estimates.items():
        path = entry.pop("path")
        result[name] = dict(**entry, **score(path, gps, travel))
    return dict(**doc, trace=stored["id"], travel_m=float(travel[-1]), methods=result)


def select(root, folder, out, verify):
    trials = {}
    for n in (*DEV, *CHECK):
        route = record.route(n)
        trials[n] = replay(
            root,
            folder,
            out / "development",
            route,
            PRIMARY,
            "clean",
            verify,
            sweep=n in DEV,
        )
        print(n, trials[n]["id"], flush=True)
    reports = {str(n): compare(root, record.route(n), v) for n, v in trials.items()}
    options = reports[str(DEV[0])]["methods"]
    costs = {
        name: float(
            np.mean([reports[str(n)]["methods"][name]["rms_per_m"] for n in DEV])
        )
        for name in options
    }
    choice = min(costs, key=lambda name: (costs[name], name))
    if choice not in methods.CANDIDATES:
        raise ValueError("retain the best exploratory option explicitly before testing")
    info = dict(
        format="sky-selection-1",
        source=sources(),
        cost=costs,
        selected=choice,
        reports=reports,
    )
    key = record.write(out / "selection.json", canonical(info), verify)
    print(choice, key)


def decision(entry, choice):
    report = entry["methods"]
    primary = report[choice]
    return dict(
        coverage=entry["intervals"] > 0 and entry["stopped"] in ("capture_gap", None),
        **{
            name + "_rms": primary["horizontal_m"]["rms"]
            < report[name]["horizontal_m"]["rms"]
            for name in PREVIOUS
        },
        **{
            name + "_last": primary["last"]["horizontal_m"]
            < report[name]["last"]["horizontal_m"]
            for name in PREVIOUS
        },
    )


def selected(out, expected):
    raw = (out / "selection.json").read_bytes()
    x = parse(raw)
    choice = x["selected"]
    if (
        digest(raw) != expected
        or x["format"] != "sky-selection-1"
        or x["source"] != sources()
        or choice not in methods.CANDIDATES
        or choice != min(x["cost"], key=lambda k: (x["cost"][k], k))
    ):
        raise ValueError("unlocked heading comparison")
    return choice


def test(root, folder, out, routes, expected, verify):
    choice = selected(out, expected)
    reports = {}
    trials = {}
    for n, route in routes.items():
        for name in METHODS:
            for fault in methods.FAULTS:
                key = f"{n:02}-{name}-{fault}"
                trials[(n, key)] = replay(
                    root, folder, out / "held", route, name, fault, verify
                )
                print(key, trials[(n, key)]["id"], flush=True)
    for (n, tag), item in trials.items():
        reports[tag] = compare(root, routes[n], item, folder=folder)
    checks = {
        str(n): decision(reports[f"{n:02}-{PRIMARY}-clean"], choice) for n in TEST
    }
    report = dict(
        format="sky-comparison-1",
        selection=expected,
        choice=choice,
        checks=checks,
        passes=all(all(crit.values()) for crit in checks.values()),
        reports=reports,
        approval=False,
    )
    identity = record.write(out / "comparison.json", canonical(report), verify)
    print(report["passes"], identity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("collect", "select", "test"))
    p.add_argument("root", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archives", type=Path)
    p.add_argument("--expected")
    p.add_argument("--camera", choices=METHODS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.phase == "select":
        if a.archives or a.expected or a.camera:
            p.error("development does not accept held data")
        select(a.root, a.observations, a.out, a.verify)
        return
    if not a.archives or not a.expected:
        p.error("supply the two archive digests and prior selection")
    selected(a.out, a.expected)
    routes = held(a.archives)
    if a.phase == "collect":
        for route in routes.values():
            for name in (a.camera,) if a.camera else METHODS:
                print(
                    route.number,
                    name,
                    collect(a.root, a.observations, route, name, a.verify),
                    flush=True,
                )
    else:
        if a.camera:
            p.error("test requires both camera readers")
        test(a.root, a.observations, a.out, routes, a.expected, a.verify)


if __name__ == "__main__":
    main()
