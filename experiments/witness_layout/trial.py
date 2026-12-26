"""Paired synthetic placement comparison with a frozen geometry-only survey."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import cv2 as cv
import numpy as np

from optical_release import instrument as I, trial as O, score as S
from release_reference import trial as prior, fixture as F, observer as A, rays
from rover_replay.records import canonical, digest, natural, parse
from study_io.blocks import Archive

from . import fixture, placement as P, observer as H, visibility as V

SIZES = dict(matched=144, appearance=96, negative=72)
START = 1296100000
PILOT = 1296120000
RAW = "raw"
LAYOUT = "bdcf25cb05132a7803104ec785fb35a1795569ecdea65712be0c8ba2546a2ec1"


def layouts():
    raw = Path(__file__).with_name("layout.json").read_bytes()
    issued = parse(raw)
    chosen = tuple(tuple(v) for v in issued["chosen"]["centers_mm"])
    if (
        digest(raw) != LAYOUT
        or issued["format"] != "witness-positions-v1"
        or issued["source"] != "synthetic-pilot"
        or issued["approval"] is not False
        or issued["layout"] != P.M.LAYOUT
        or issued["algorithm"] != digest(Path(P.__file__).read_bytes())
        or issued["renderer"] != digest(Path(rays.__file__).read_bytes())
        or issued["native"]["centers_mm"] != [list(x) for x in P.NATIVE]
        or len(chosen) != 2
        or not all(x in P.grid() for x in chosen)
        or not chosen[0][0] < 0 < chosen[1][0]
        or P.dist(*chosen) < P.SEPARATION
    ):
        raise ValueError("unknown witness layout")
    return dict(native=P.NATIVE, relocated=chosen), digest(raw)


def scene(part, i, pilot):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(O.T.fixture(part, i, pilot), seed=seed)


def prepare(item, choice, views, plan, profile, layout, collect):
    run = I.launch(item, choice.release)
    obs = prior.T.follow(run, item.seed)
    eyes = views[0]["cameras"]
    z = rays.expose(run.sim, obs.window, eyes, item.seed, item.style)
    slides = O.gripper(run.result.get("trace", ()), obs)
    observed = {k: {} for k in layout}
    extras = {}
    request = None
    if z is not None:
        snapshot = obs.window[-1][1]
        layers = [F.layer(run.sim, snapshot, c) for c in eyes]
        joints = F.encoders(run.sim, snapshot, item.seed)
        for key, cameras, q, renders in fixture.windows(
            eyes, layers, joints, z, item.seed, layout
        ):
            first = None
            for name, centers in layout.items():
                images, _ = renders[name]
                observer = H.Review(
                    cameras,
                    z,
                    slides,
                    images,
                    q,
                    plan["marker_mm"],
                    profile,
                    centers=centers,
                )
                if first is not None:
                    observer.reuse(first)
                outcome = observer.result()
                if first is None:
                    if name != "native" or observer.marks[1] != H.M.assess(
                        observer.marks[0]
                    ):
                        raise ValueError("native witness fit changed")
                    first = observer
                observed[name][key] = dict(
                    sensors=prior.sensor_key(cameras, images, q),
                    review=outcome,
                )
                if key in collect:
                    extras[name, key] = (item, choice, run, obs, cameras, z, images, q)
        visible = observed["native"]["nominal"]["review"]["visible"]
        request = V.request(eyes, z, visible)
    # Every verdict and any additional camera request are now fixed. The
    # following evaluator-only labels never participate in sensor decisions.
    seal = digest(canonical([observed, request]))
    hidden = {}
    residual = {}
    extra = None
    if z is not None:
        for name, rows in observed.items():
            actual = fixture.locations(item.seed, "nominal", layout[name])
            hidden[name] = V.observe_missing(
                run.sim, snapshot, eyes, actual, rows["nominal"]["review"]["visible"]
            )
            residual[name] = {
                key: [
                    F.residual_mm(item.seed, key, prior.Change(**f["change"]))
                    for f in value["review"]["frames"]
                ]
                for key, value in rows.items()
            }
        extra, pair = V.virtual(
            run.sim, snapshot, eyes, layers, item.seed, request, collect=bool(collect)
        )
        if collect and pair:
            extras["additional"] = pair
    read = O.measure(
        run, obs, eyes, z, obs.force_n is not None and prior.T.magnitude(item.seed) > 0
    )
    prior.T.label(item, choice, run, obs, read, plan["marker_mm"])
    return dict(
        observed=observed,
        seal=seal,
        additional=extra,
        residual_mm=residual,
        hidden=hidden,
        measurements={RAW: read},
    ), extras


def evaluate(part, i, b, pilot, profile, layout, *, collect=()):
    item = scene(part, i, pilot)
    plan, choice, views = O.approach(item, b)
    receipt = digest(canonical(plan))
    if choice and item.label == "pick":
        data, payload = prepare(item, choice, views, plan, profile, layout, collect)
    else:
        observed = {k: {} for k in layout}
        data = dict(
            observed=observed,
            seal=digest(canonical([observed, None])),
            additional=None,
            residual_mm={},
            hidden={},
            measurements={RAW: None},
        )
        payload = {}
    return dict(
        index=i, scene=asdict(item), plan=plan, receipt=receipt, **data
    ), payload


def verdict(row, name, key, method):
    if not row["observed"][name]:
        return A.withheld("no_capture" if row["plan"]["command"] else "grip_hold")
    return row["observed"][name][key]["review"]["methods"][method]


def validate_layout(row, name, profile):
    observed = row["observed"][name]
    read = row["measurements"][RAW]
    common = {
        k: dict(
            v,
            review=dict(
                v["review"], methods={m: v["review"]["methods"][m] for m in A.METHODS}
            ),
        )
        for k, v in observed.items()
    }
    check = dict(row, observed=common, residual_mm=row["residual_mm"][name])
    for key, value in observed.items():
        prior.validate_pair(check, key, read, profile)
        review = value["review"]
        if set(review["methods"]) != set(H.METHODS):
            raise ValueError("missing witness reviewer")
        for k in H.EXTRA:
            result = review["methods"][k]
            if result["reason"] != "accepted":
                if result["state"] != "withheld":
                    raise ValueError("overrode reference refusal")
                continue
            if not A.plane.passed(tuple(A.plane.Plane(**p) for p in review["planes"])):
                raise ValueError("overrode depth plane")
            v = review["frames"][result["frame"]]
            if (
                v["arm"]["reason"] != "consistent"
                or result["radius_mm"] != v["optical_radius_mm"]
            ):
                raise ValueError("changed supplemental arm check")
            decision = O.D.classify(
                v["pose"], row["plan"]["marker_mm"], v["optical_radius_mm"]
            )
            if S.require_jaw(decision, read["jaw"]) != result["state"]:
                raise ValueError("changed endpoint declaration")
        if key == "nominal":
            missed = V.hidden(review["visible"])
            rows = row["hidden"][name]
            if [(r["eye"], r["code"]) for r in rows] != missed or any(
                sum(v["surfaces"].values()) != v["ink"]
                or sum(v["solids"].values())
                + sum(v["surfaces"].get(k, 0) for k in ("visible", "void"))
                != v["ink"]
                for v in rows
            ):
                raise ValueError("different missing marker geometry")


def vector(row, part, pilot, profile):
    item = scene(part, row["index"], pilot)
    read = row["measurements"][RAW]
    plan = row["plan"]
    proposed = plan["command"] is not None
    capture = bool(read and read["view"])
    extra = row["additional"]
    request = extra["request"] if extra else None
    observed = row["observed"]
    if (
        row["scene"] != asdict(item)
        or row["receipt"] != digest(canonical(plan))
        or plan["marker_mm"] != O.marker(item.seed).tolist()
        or proposed != plan["grip"]["proposed"]
        or (plan["selection"] is not None) != proposed
        or (read is not None) != (proposed and item.label == "pick")
        or row["seal"] != digest(canonical([observed, request]))
        or set(observed) != set(fixture.LAYOUTS)
        or any(
            set(v) != (set(F.CASES) if capture else set()) for v in observed.values()
        )
        or bool(row["hidden"]) != capture
    ):
        raise ValueError("changed placement trial")
    if read:
        O.validate_sensor(read, plan["marker_mm"])
        continued = bool(
            read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"] is not None)
        )
        if read["force_n"] != (prior.T.force(item.seed) if continued else None) or (
            read["applied"] != (continued and prior.T.magnitude(item.seed) > 0)
        ):
            raise ValueError("different hidden force")
    if capture:
        for name in fixture.LAYOUTS:
            validate_layout(row, name, profile)
        for k in F.CASES:
            a, b = (observed[name][k] for name in fixture.LAYOUTS)
            if (
                any(a["sensors"][y] != b["sensors"][y] for y in ("transforms", "q"))
                or a["review"]["frames"][0] != b["review"]["frames"][0]
            ):
                raise ValueError("different base sensor readings")
        if bool(request) != bool(row["hidden"]["native"]):
            raise ValueError("changed additional viewpoint selection")
    if request and abs(np.linalg.norm(request["shift_mm"]) - V.TRAVEL_MM) > 1e-9:
        raise ValueError("unexpected additional sensor movement")
    events = O.events(row, RAW)
    states = [
        [
            [S.STATES.index(verdict(row, name, key, m)["state"]) for m in H.METHODS]
            for key in F.CASES
        ]
        for name in fixture.LAYOUTS
    ]
    return dict(
        events=np.array([events[k] for k in O.EVENTS], np.uint8),
        states=np.array(states, np.uint8),
    )


def repository(folder, part, b, pilot, layout_key):
    def check(arrays, n):
        y = arrays["events"]
        x = arrays["states"]
        if (
            set(arrays) != {"events", "states"}
            or y.dtype != np.uint8
            or y.max() > 1
            or y.shape != (n, len(O.EVENTS))
            or x.dtype != np.uint8
            or x.max() >= len(S.STATES)
            or x.shape != (n, len(fixture.LAYOUTS), len(F.CASES), len(H.METHODS))
        ):
            raise ValueError("invalid placement event arrays")

    recipe = dict(
        format="witness-placement-study-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        cases=list(F.CASES),
        layouts=list(fixture.LAYOUTS),
        methods=list(H.METHODS),
        states=list(S.STATES),
        events=list(O.EVENTS),
        prior=prior.repository(folder, part, b, pilot).key,
        layout=layout_key,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (P, H, V, fixture)
        },
    )
    return Archive(folder / part, recipe, check)


def load(folder, part, b, pilot, profile, key):
    src = repository(folder, part, b, pilot, key)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        result = vector(row, part, pilot, profile)
        if row["index"] != i or any(
            not np.array_equal(result[k], v) for k, v in arrays.items()
        ):
            raise ValueError("changed placement ledger")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    O.arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = O.E.Readers.load()
    profile = A.Profile.issued()
    layout, receipt = layouts()

    def generate(i):
        row, _ = evaluate(part, i, b, a.pilot, profile, layout)
        return row, vector(row, part, a.pilot, profile)

    for part in a.parts:
        src = repository(a.root, part, b, a.pilot, receipt)
        key = src.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, current = load(a.root, part, b, a.pilot, profile, receipt)
        if current != key:
            raise ValueError("changed placement study")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
