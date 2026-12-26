"""Independent calibration and transfer comparison for the paired color veto."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np

from grasp_revisit import recording as R, trial as T
from grip_search.choose import shift
from near_surface import archive as earlier
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import archive as A, bundles, calibrate, confirm as C, policy as P, summary

SIZES = dict(small=360, stress=144, solid=144, mixed=144, negative=216)


def calibration(bundle, pilot):
    scores = []
    inputs = []
    first = 1281001000 if pilot else 1281000000
    count = 32 if pilot else 384
    for i in range(count):
        item = T.Scene(first + i, "empty", "holes")
        spec, rgb, z = calibrate.unpack(item)
        inputs.append(digest(canonical(spec)))
        prior = P.inspect(
            spec, rgb, z, bundle.readers, bundle.model, bundle.limits, only="guarded"
        )
        d = prior.decisions["guarded"]
        if d.frames == 9 and d.proposed:
            score = C.measure(R.prepare(spec, rgb, z).final, rgb, z, {"d": d})["d"]
            if score is not None:
                scores.append(score)
        if (i + 1) % 24 == 0:
            print("calibration", i + 1, len(scores), flush=True)
    return dict(
        **C.identity(),
        pilot=pilot,
        first=first,
        count=count,
        inputs=digest(canonical(inputs)),
        scores=scores,
        thresholds=C.cutoffs(scores, pilot=pilot),
    )


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (1281120000 if pilot else 1281100000) + list(SIZES).index(part) * 1000 + i
    original = (
        A.fixture("small0", i % 180, pilot)
        if part == "small"
        else A.fixture(part, i, pilot)
    )
    return replace(original, seed=seed)


def texture(spec, rgb, z, d, seed):
    """Perturb only the additional veto. Freeze the underlying proposal."""
    if d.frames != 9 or not d.proposed:
        return None
    pair = R.prepare(spec, rgb, z).final
    changed = earlier.pattern(rgb, seed)
    fixed = tuple(
        replace(v, image=replace(v.image, rgb=changed[v.index, -1])) for v in pair
    )
    return C.measure(fixed, changed, z, {"fixed": d})["fixed"]


def run(part, i, bundle, limits, pilot=False):
    item = fixture(part, i, pilot)
    spec, rgb, z = calibrate.unpack(item)
    choices = C.inspect(spec, rgb, z, bundle, limits)
    # The pattern intervention is a secondary sensitivity score only.
    patterned = texture(spec, rgb, z, choices.decisions["guarded"], item.seed)
    scored = T.score(item, choices.decisions, profile=A.previous.PROFILE)
    for k, d in choices.decisions.items():
        v = scored[k]
        if d.proposed:
            v.setdefault("shift_m", shift(d.choice.pick))
        v.update(
            lost=v.get("reason") == "lost_grip",
            site=digest(canonical(asdict(d.choice.pick))) if d.proposed else None,
            landing_xy=list(d.landing.offset_m) if d.proposed else None,
        )
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        scores=choices.scores,
        pattern=patterned,
        outcomes=scored,
        initial_selection=choices.prior.initial_selection,
    )
    return row, dict(events=vector(row, limits))


def vector(row, limits):
    values = row["outcomes"]
    negative = row["scene"]["label"] != "pick"
    if (
        set(values) != set(C.METHODS)
        or set(row["scores"]) != set(C.PARENTS)
        or type(row["initial_selection"]) is not bool
        or len({d["frames"] for d in values.values()}) != 1
    ):
        raise ValueError("incomplete comparison")
    for q in [*row["scores"].values(), row["pattern"]]:
        if q is not None and (
            set(q) != set(C.CHECKS)
            or not 0 <= q["appearance"] <= q["corroborated"] < 1000
        ):
            raise ValueError("invalid projected contrast")
    events = []
    for k in C.METHODS:
        d = values[k]
        A.check_outcome(d, negative)
        if k in C.RULES:
            origin, metric = C.RULES[k]
            base = values[origin]
            score = row["scores"][origin]
            active = base["frames"] == 9 and base["proposed"]
            reverse = (
                k == "smoothed_forward"
                and active
                and not values["baseline"]["proposed"]
                and base["shift_m"] < 0
            )
            why = None
            if active:
                if reverse:
                    why = "rearward"
                elif score is None:
                    why = "paired_support"
                elif score[metric] > limits[metric]:
                    why = "paired_veto"
            if (why is None and d != base) or (
                why is not None and (d["proposed"] or d["outcome"] != why)
            ):
                raise ValueError("changed or unaccounted motion")
        events.append([int(d[f]) for f in A.EVENTS])
    return np.asarray(events, "u1")


def validate(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(C.METHODS), len(A.EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid event block")


def repository(root, part, key, pilot):
    config = dict(
        format="corroborated-transfer-v1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 12,
        methods=list(C.METHODS),
        events=list(A.EVENTS),
        profile=A.previous.PROFILE.sha256,
        threshold=key,
        observer=C.identity(),
        prior=A.code(),
        trial=digest(Path(__file__).read_bytes()),
        pattern=digest(Path(earlier.__file__).read_bytes()),
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, config, validate)


def load(root, part, key, limits, pilot=False):
    src = repository(root, part, key, pilot)
    rows = []
    for i, (r, arrays) in enumerate(src.read()):
        if r["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(r, limits), arrays["events"]
        ):
            raise ValueError("changed trial or action")
        rows.append(r)
    return rows, src.inventory()[1]


def summarize(rows, limits):
    methods = {k: summary.tally([r["outcomes"][k] for r in rows]) for k in C.METHODS}
    paired = {}
    for new, old in (
        ("corroborated", "baseline"),
        ("corroborated", "guarded"),
        ("corroborated", "appearance"),
        ("smoothed_forward", "baseline"),
        ("smoothed", "baseline"),
        ("all_sites", "baseline"),
    ):
        paired[new + "_minus_" + old] = summary.contrast(rows, new, old)
    cases = [
        r
        for r in rows
        if r["outcomes"]["guarded"]["frames"] == 9
        and r["outcomes"]["guarded"]["proposed"]
    ]
    given = np.array([r["outcomes"]["corroborated"]["proposed"] for r in cases], int)
    changed = np.array(
        [
            r["pattern"] is not None
            and r["pattern"]["corroborated"] <= limits["corroborated"]
            for r in cases
        ],
        int,
    )
    incidents = [
        dict(
            seed=r["scene"]["seed"],
            outcomes={
                k: (
                    "contact"
                    if d["unintended_contact"]
                    else "lost"
                    if d["lost"]
                    else "verified"
                    if d["verified"]
                    else "held"
                )
                for k, d in r["outcomes"].items()
            },
        )
        for r in rows
        if any(d["unintended_contact"] or d["lost"] for d in r["outcomes"].values())
    ]
    return dict(
        n=len(rows),
        initial_selection=sum(r["initial_selection"] for r in rows),
        methods=methods,
        paired_pp=paired,
        incidents=incidents,
        pattern=dict(
            eligible=len(cases),
            retained=int(given.sum()),
            pattern_retained=int(changed.sum()),
            difference_pp=summary.estimate(changed - given) if cases else None,
        ),
    )


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for action in ("calibrate", "run", "score"):
        sub = commands.add_parser(action)
        sub.add_argument("thresholds", type=Path)
        if action != "calibrate":
            sub.add_argument("root", type=Path)
        if action == "run":
            sub.add_argument("parts", nargs="+", choices=SIZES)
        if action == "score":
            sub.add_argument("output", type=Path)
        sub.add_argument("--verify", action="store_true")
        sub.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    bundle = bundles.load()
    if a.command == "calibrate":
        data = calibration(bundle, a.pilot)
        print(
            R.save(a.thresholds, canonical(data) + b"\n", a.verify), data["thresholds"]
        )
        return
    limits, key = C.limits(a.thresholds, pilot=a.pilot)
    if a.command == "run":
        for part in a.parts:
            src = repository(a.root, part, key, a.pilot)
            result = src.publish(
                lambda i: run(part, i, bundle, limits, a.pilot),
                verify=a.verify,
                progress=lambda n, t: print(
                    part, n, src.recipe["groups"], round(t, 1), flush=True
                ),
            )
            if load(a.root, part, key, limits, a.pilot)[1] != result:
                raise ValueError("different corroboration inventory")
            print(part, result, flush=True)
        return
    groups, receipts = {}, {}
    for part in SIZES:
        rows, receipts[part] = load(a.root, part, key, limits, a.pilot)
        groups[part] = summarize(rows, limits)
        print(
            part,
            {
                k: [v["verified"], v["unintended_contact"], v["lost"]]
                for k, v in groups[part]["methods"].items()
            },
        )
    doc = dict(
        format="corroborated-transfer-score-v1",
        scope="synthetic",
        pilot=a.pilot,
        threshold=key,
        parts=receipts,
        groups=groups,
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
