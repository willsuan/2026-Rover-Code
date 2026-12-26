"""Fresh paired stationary transfers with true contact and release scoring."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np

from grasp_revisit import archive as previous, trial as T
from grip_search import archive as G
from near_surface import sites, transfer
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import bundles, calibrate, color, motion, policy as P, rays


SMALL = ("small0", "small1")
SIZES = dict(small0=180, small1=180, stress=240, solid=216, mixed=288, negative=432)
EVENTS = (*G.FIELDS, "lost")
STAGES = (
    "prefix",
    "inherited",
    "motion",
    "misregistered",
    "unsupported",
    "unstable",
    "clearance",
)


def count(part, pilot):
    if part not in SIZES:
        raise ValueError("unknown trajectory partition")
    return 12 if pilot else SIZES[part]


def fixture(part, i, pilot=False):
    natural(i, 0, count(part, pilot) - 1)
    seed = (1280020000 if pilot else 1280030000) + 1000 * list(SIZES).index(part) + i
    if part in SMALL:
        return G.Small(seed, "low", "holes")
    if part == "stress":
        return T.Scene(seed, T.SHIFTS[i % 2], "holes")
    if part == "solid":
        return T.Scene(seed, T.barriers.CASES[i % 6], "holes")
    style = T.scene.DISTORTIONS[i % 6]
    j = i // 6
    if part == "negative":
        label = T.WRONG[(i if pilot else j) % len(T.WRONG)]
        case = T.barriers.CASES[(i // 72 + j + i % 6) % 6]
        return T.Scene(seed, case, style, label)
    if j % 2 == 0:
        return G.Small(seed, "low", style)
    case = T.SHIFTS[j // 4 % 2] if j % 4 == 1 else T.barriers.CASES[j // 4 % 6]
    return T.Scene(seed, case, style)


def reference(spec, rgb, depth, bundle, result):
    """Compare the short path with both the full old and isolated new readers."""
    full = sites.inspect(spec, rgb, depth, *bundle.readers)
    small = P.inspect(
        spec, rgb, depth, bundle.readers, bundle.model, bundle.limits, only="guarded"
    )
    if (
        result.decisions["baseline"] != full.decisions["color_search"]
        or result.initial_selection != full.original.initial_selection
        or any(result.decisions[k] != v for k, v in small.decisions.items())
    ):
        raise ValueError("different decision on the same record")


def run(part, i, bundle, pilot=False, *, compare=False):
    item = fixture(part, i, pilot)
    spec, rgb, z = calibrate.unpack(item)
    result = P.inspect(spec, rgb, z, bundle.readers, bundle.model, bundle.limits)
    if compare:
        reference(spec, rgb, z, bundle, result)
    # Hidden masks, object type, pose, mass, friction and obstacle placement
    # enter only after all decisions are frozen.
    outcomes = T.score(item, result.decisions, profile=previous.PROFILE)
    for k, d in result.decisions.items():
        out = outcomes[k]
        out.update(
            lost=out.get("reason") == "lost_grip",
            site=digest(canonical(asdict(d.choice.pick))) if d.proposed else None,
            landing_xy=list(d.landing.offset_m) if d.proposed else None,
        )
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        stage=result.stage,
        adaptive=result.adaptive_reason,
        initial_selection=result.initial_selection,
        counts=result.counts,
        agreement={
            k: [asdict(v) for v in values] for k, values in result.agreement.items()
        },
        outcomes=outcomes,
    )
    return row, dict(events=vector(row, bundle.limits))


def check_outcome(d, negative):
    active = d["proposed"] and not negative
    verified = bool(
        active
        and d["mechanical"]
        and d["visible"] is True
        and not d["unintended_contact"]
        and d["physical"] == "verified"
        and d["witness"] == "verified"
    )
    if (
        any(type(d[k]) is not bool for k in EVENTS)
        or d["frames"] not in (5, 9)
        or d["proposed"] != (d["outcome"] == "observed")
        or d["proposed"] != d["selected"]
        or d["wrong_tool"] != (negative and d["selected"])
        or d["lost"] != (d.get("reason") == "lost_grip")
        or d["unintended_contact"] != (d.get("obstacle_hit") is not None)
        or active != ("transfer" in d)
        or d["mechanical"] != ("evidence" in d)
        or not active
        and (d["mechanical"] or d["unintended_contact"] or d["lost"])
        or any(
            (d[k] is not None) != d["proposed"]
            for k in ("site", "landing_xy", "proposal")
        )
        or d["verified"] != verified
        or verified
        and d["lost"]
    ):
        raise ValueError("inconsistent release or motion")
    if d["proposed"]:
        xy = d["landing_xy"]
        if (
            not d["landing"]["allowed"]
            or len(d["site"]) != 64
            or len(xy) != 2
            or not np.isfinite(xy).all()
            or np.linalg.norm(xy) > 0.020001
            or active
            and d["turn_rad"] not in transfer.L.TURNS
        ):
            raise ValueError("invalid landing")


def vector(row, limits):
    outcomes = row["outcomes"]
    stage = row["stage"]
    baseline = outcomes["baseline"]
    short = baseline["frames"] == 5
    negative = row["scene"]["label"] != "pick"
    if (
        set(outcomes) != set(P.METHODS)
        or type(row["initial_selection"]) is not bool
        or stage not in STAGES
        or short != (stage == "prefix")
        or set(row["agreement"]) != (set() if short else set(motion.METHODS))
        or len({d["frames"] for d in outcomes.values()}) != 1
        or baseline["proposed"]
        and not row["initial_selection"]
    ):
        raise ValueError("inconsistent reader comparison")
    gates = {}
    for k, pair in row["agreement"].items():
        if len(pair) != 2 or any(
            not 0 <= q["score"] <= 1
            or not 0 <= q["foreground"] <= q["overlap"] <= 160**2
            for q in pair
        ):
            raise ValueError("invalid observed agreement")
        gates[k] = max(q["score"] for q in pair) > limits[k]
    events = []
    shared = {}
    for k in P.METHODS:
        d = outcomes[k]
        check_outcome(d, negative)
        stopped = not short and k != "baseline" and gates[P.SCORE[k]]
        if (
            stopped != (d["outcome"] == "motion")
            or (short or baseline["proposed"] and not stopped)
            and d != baseline
        ):
            raise ValueError("changed exposure, veto or inherited action")
        if d["proposed"]:
            if not baseline["proposed"] and (
                stage not in ("clearance", "unstable")
                or stage != row["adaptive"]
                or d["prior_cluster"] is None
                or not 0 <= d["prior_cluster"] < 4
                or not negative
                and k in P.HEADWARD
                and d["shift_m"] < 0
            ):
                raise ValueError("ineligible new grip")
            action = (d["site"], *d["landing_xy"], d.get("turn_rad"))
            proof = (d.get("transfer"), d.get("evidence"), d["verified"])
            if shared.setdefault(action, proof) != proof:
                raise ValueError("contradictory physical evidence")
        events.append([int(d[f]) for f in EVENTS])
    return np.asarray(events, "u1")


def validate(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(P.METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("incorrect event structure")


def code():
    files = [bundles, calibrate, color, motion, P, rays, G]
    return dict(
        previous=previous.code(),
        readers=sites.identity(),
        sources={m.__name__: digest(Path(m.__file__).read_bytes()) for m in files},
        archive=digest(Path(__file__).read_bytes()),
    )


def repository(root, part, pilot):
    recipe = dict(
        format="stationary-grip-comparison-v1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=count(part, pilot),
        chunk=3 if pilot else 12,
        methods=list(P.METHODS),
        events=list(EVENTS),
        readers=bundles.KEY,
        profile=previous.PROFILE.sha256,
        code=code(),
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, bundle, pilot=False):
    src = repository(root, part, pilot)
    rows = []
    for i, (row, data) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row, bundle.limits), data["events"]
        ):
            raise ValueError("scene order or outcome changed")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=SIZES)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--reference", action="store_true")
    a = p.parse_args()
    bundle = bundles.load()
    for part in a.parts:
        src = repository(a.root, part, a.pilot)
        key = src.publish(
            lambda i: run(part, i, bundle, a.pilot, compare=a.reference),
            verify=a.verify,
            progress=lambda i, t: print(
                part, i, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        if load(a.root, part, bundle, a.pilot)[1] != key:
            raise ValueError("different measurement inventory")
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
