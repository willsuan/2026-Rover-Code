"""Pair each reference challenge with exactly the same physical release and depth."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release import trial as O, instrument as I, score as S
from release_mixture import trial as T
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from table_witness.measure import Change

from . import fixture as F, observer as A, bridge as B

SIZES = dict(matched=192, appearance=96, negative=72)
START = 1294100000
PILOT = 1294120000
RAW = "raw"


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(O.T.fixture(part, i, pilot), seed=seed)


def sensor_key(cameras, images, q):
    return dict(
        transforms=digest(canonical(cameras)),
        auxiliary=[digest(image.tobytes()) for image in images],
        q=q,
    )


def evaluate(part, i, b, pilot, profile, *, collect=()):
    item = fixture(part, i, pilot)
    plan, choice, views = O.approach(item, b)
    receipt = digest(canonical(plan))
    read = None
    observed = {}
    occlusion = {}
    payload = {}
    if choice and item.label == "pick":
        run = I.launch(item, choice.release)
        obs = T.follow(run, item.seed)
        eyes = views[0]["cameras"]
        z = F.scalar.expose(run.sim, obs.window, eyes, item.seed, item.style)
        slides = O.gripper(run.result.get("trace", ()), obs)
        if z is not None:
            for key, cameras, gray, q, hidden in F.windows(
                run.sim, obs.window[-1][1], eyes, z, item.seed
            ):
                observer = A.Review(
                    cameras, z, slides, gray, q, plan["marker_mm"], profile
                )
                observed[key] = dict(
                    sensors=sensor_key(cameras, gray, q),
                    review=observer.result(),
                )
                occlusion[key] = hidden
                if key in collect:
                    payload[key] = (item, choice, run, obs, cameras, z, gray, q)
    seal = digest(canonical(observed))
    # Conditions and scores are evaluator-only. The observer never sees a
    # force value, reference fault identifier, target label or true pose.
    residual = {}
    for key, value in observed.items():
        residual[key] = [
            F.residual_mm(item.seed, key, Change(**x["change"]))
            for x in value["review"]["frames"]
        ]
    if choice and item.label == "pick":
        read = O.measure(
            run, obs, eyes, z, obs.force_n is not None and T.magnitude(item.seed) > 0
        )
        T.label(item, choice, run, obs, read, plan["marker_mm"])
    row = dict(
        index=i,
        scene=asdict(item),
        plan=plan,
        receipt=receipt,
        observed=observed,
        seal=seal,
        occlusion=occlusion,
        residual_mm=residual,
        measurements={RAW: read},
    )
    return row, payload


def answer(row, key, method):
    if not row["observed"]:
        return A.withheld("no_capture" if row["plan"]["command"] else "grip_hold")
    return row["observed"][key]["review"]["methods"][method]


def validate_pair(row, key, read, profile):
    seed = row["scene"]["seed"]
    x = row["observed"][key]
    base = row["observed"]["nominal"]
    cameras = x["sensors"]
    expected = base["sensors"]
    q = np.array(expected["q"], float)
    if key in ("encoder", "coupled"):
        q[0] += F.BIAS_RAD
    if (
        q.tolist() != cameras["q"]
        or len(cameras["auxiliary"]) != 2
        or (
            key not in ("plate", "shared", "missing", "coupled")
            and cameras["auxiliary"] != expected["auxiliary"]
        )
        or (
            key not in ("both", "one", "common", "tilt")
            and cameras["transforms"] != expected["transforms"]
        )
    ):
        raise ValueError("different sensor intervention")
    view = x["review"]
    frames = view["frames"]
    verdicts = view["methods"]
    actual = [F.residual_mm(seed, key, Change(**x["change"])) for x in frames]
    if (
        view["jaw"] != read["jaw"]
        or set(verdicts) != set(A.METHODS)
        or Change(
            **dict(frames[0]["change"], xy_mm=tuple(frames[0]["change"]["xy_mm"]))
        )
        != Change()
        or row["residual_mm"][key] != actual
        or key not in ("both", "one", "common", "tilt")
        and (
            frames[0]["pose"] != read["view"]["estimates"]["paired"]
            or frames[0]["optical_radius_mm"]
            != S.C.radius(read["view"], profile.optical)
        )
    ):
        raise ValueError("inconsistent paired measurements")
    for name, v in verdicts.items():
        if v["reason"] != "accepted":
            if v["state"] != "withheld":
                raise ValueError("reference refusal was overridden")
            continue
        j = natural(v["frame"], 0, len(frames) - 1)
        frame = frames[j]
        if (
            name in ("independent", "independent_margin", "arm_only", "fallback")
            and frame["arm"]["reason"] != "consistent"
        ):
            raise ValueError("arm disagreement was ignored")
        radius = frame["optical_radius_mm"]
        if radius is not None and name in ("margin", "independent_margin"):
            radius += view["registration_radius_mm"]
        state = S.require_jaw(
            O.D.classify(frame["pose"], row["plan"]["marker_mm"], radius), view["jaw"]
        )
        if state != v["state"] or radius != v["radius_mm"]:
            raise ValueError("different optical result")


def vector(row, part, pilot, profile):
    item = fixture(part, row["index"], pilot)
    read = row["measurements"][RAW]
    observed = row["observed"]
    plan = row["plan"]
    proposed = plan["command"] is not None
    keys = set(F.CASES) if read and read["view"] else set()
    if (
        row["scene"] != asdict(item)
        or row["receipt"] != digest(canonical(plan))
        or plan["marker_mm"] != O.marker(item.seed).tolist()
        or proposed != plan["grip"]["proposed"]
        or (plan["selection"] is not None) != proposed
        or (read is not None) != (proposed and item.label == "pick")
        or row["seal"] != digest(canonical(observed))
        or set(observed) != keys
        or set(row["occlusion"]) != keys
        or set(row["residual_mm"]) != keys
    ):
        raise ValueError("changed post-release review")
    if read:
        O.validate_sensor(read, plan["marker_mm"])
        continued = bool(
            read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"] is not None)
        )
        if read["force_n"] != (T.force(item.seed) if continued else None) or read[
            "applied"
        ] != (continued and T.magnitude(item.seed) > 0):
            raise ValueError("changed physical stimulus")
    for key in observed:
        validate_pair(row, key, read, profile)
    flags = O.events(row, RAW)
    encoded = [
        [S.STATES.index(answer(row, key, m)["state"]) for m in A.METHODS]
        for key in F.CASES
    ]
    return dict(
        events=np.array([flags[k] for k in O.EVENTS], np.uint8),
        states=np.array(encoded, np.uint8),
    )


def repository(folder, part, b, pilot):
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
            or x.shape != (n, len(F.CASES), len(A.METHODS))
        ):
            raise ValueError("inconsistent reference arrays")

    recipe = dict(
        format="receiving-reference-study-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        cases=list(F.CASES),
        methods=list(A.METHODS),
        states=list(S.STATES),
        events=list(O.EVENTS),
        prior=O.repository(folder, part, b, pilot).key,
        survey=B.SURVEY,
        optical=A.R.PROFILE,
        registration=A.TABLE_PROFILE,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (F, F.scalar, A, B, A.R, A.K, A.F, A.M, A.plane, O, S, S.C, T, T.W)
        },
    )
    return Archive(folder / part, recipe, check)


def load(folder, part, b, pilot, profile):
    src = repository(folder, part, b, pilot)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        result = vector(row, part, pilot, profile)
        if row["index"] != i or any(
            not np.array_equal(result[k], v) for k, v in arrays.items()
        ):
            raise ValueError("changed reference decisions")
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

    def generate(i):
        row, _ = evaluate(part, i, b, a.pilot, profile)
        return row, vector(row, part, a.pilot, profile)

    for part in a.parts:
        src = repository(a.root, part, b, a.pilot)
        key = src.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, current = load(a.root, part, b, a.pilot, profile)
        if current != key:
            raise ValueError("changed reference study")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
