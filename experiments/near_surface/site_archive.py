"""Matched mechanical evaluation of the same-camera search and height change."""

from __future__ import annotations
from dataclasses import replace, asdict
import io
from pathlib import Path
import numpy as np
from rover_replay.records import digest, canonical, natural
from study_io.blocks import Archive
from . import sites as S, height_trial as H, transfer as T

EVENTS = (*T.old.FIELDS, "lost")
PARTS = tuple(T.SIZES)


def fixture(part, i, pilot):
    # Keep the earlier strata, but give every observation a fresh physical seed.
    item = T.fixture(part, i, pilot)
    seed = (93620000 if pilot else 93656000) + PARTS.index(part) * 2000 + i
    return replace(item, seed=seed)


def run(part, i, readers, pilot):
    item = fixture(part, i, pilot)
    spec, buffer = item.images()
    if digest(buffer) != spec["sha256"]:
        raise ValueError("capture changed")
    with np.load(io.BytesIO(buffer), allow_pickle=False) as z:
        choices = S.inspect(spec, z["rgb"], z["depth"], *readers)
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        stage=choices.original.stage,
        cells=choices.original.cells,
        veto=choices.original.veto,
        attempts=choices.attempts,
        counts=choices.counts,
        outcomes=H.simulate(item, choices.decisions),
    )
    return row, dict(events=vector(row))


def validate_outcome(d, negative, delta):
    live = d["proposed"] and not negative
    verified = bool(
        live
        and d["visible"]
        and d["physical"] == "verified"
        and d["witness"] == "verified"
        and not d["unintended_contact"]
    )
    if (
        any(type(d[k]) is not bool for k in EVENTS)
        or d["frames"] not in (5, 9)
        or d["wrong_tool"] != (negative and d["selected"])
        or d["delta_m"] != delta
        or d["proposed"] != (d["outcome"] == "observed")
        or d["proposed"]
        and not d["selected"]
        or live != (d["transfer"] is not None)
        or d["mechanical"] != (d["evidence"] is not None)
        or d["unintended_contact"] != (d["obstacle_hit"] is not None)
        or d["lost"] != (d["reason"] == "lost_grip")
        or any(
            (d[k] is not None) != d["proposed"]
            for k in ("proposal", "site", "landing_xy", "turn_rad")
        )
        or not live
        and (d["lost"] or d["mechanical"] or d["unintended_contact"])
        or d["verified"] != verified
        or verified
        and (not d["mechanical"] or d["lost"])
    ):
        raise ValueError("inconsistent mechanical evidence")
    if d["proposed"]:
        xy = d["landing_xy"]
        if (
            d["turn_rad"] not in T.L.TURNS
            or len(xy) != 2
            or not np.isfinite(xy).all()
            or np.linalg.norm(xy) > 0.020001
            or len(d["site"]) != 64
        ):
            raise ValueError("unknown placement")


def vector(row):
    stage = row["stage"]
    values = row["outcomes"]
    seen = stage == "observed"
    tags = set(S.S.METHODS)
    if (
        stage not in ("parent_declined", "unsupported", "observed")
        or set(values) != set(H.METHODS)
        or set(row["attempts"]) != tags
        or any(set(row[q]) != (tags if seen else set()) for q in ("veto", "cells"))
        or len({v["frames"] for v in values.values()}) != 1
    ):
        raise ValueError("invalid site comparison")
    for k in tags:
        tried = natural(row["attempts"][k], 0, 2 * len(S.B.OFFSETS))
        a, b = values[k + "_both"], values[k + "_search"]
        veto = row["veto"].get(k, False)
        if seen:
            natural(row["cells"][k], 0, int(T.L.M.REGION.sum()))
        if (
            type(veto) is not bool
            or (not veto and (tried or a != b))
            or (veto and a["proposed"])
            or (a != b and not (tried and b["proposed"]))
            or k == "color"
            and a["proposed"] != (values["color"]["proposed"] and not veto)
        ):
            raise ValueError("veto mismatch")
    for k, source in H.CHANGED.items():
        for field in (
            "proposed",
            "selected",
            "site",
            "proposal",
            "landing_xy",
            "turn_rad",
            "outcome",
        ):
            if values[k][field] != values[source][field]:
                raise ValueError("height changed grip")
    same = {}
    result = []
    for k in H.METHODS:
        d = values[k]
        validate_outcome(
            d, row["scene"]["label"] != "pick", H.HEIGHT if k in H.CHANGED else 0.0
        )
        if d["proposed"]:
            action = (d["site"], *d["landing_xy"], d["turn_rad"], d["delta_m"])
            if not seen or same.setdefault(action, d) != d:
                raise ValueError("contradictory motion records")
        result.append([int(d[q]) for q in EVENTS])
    return np.asarray(result, "u1")


def validate(arrays, n):
    y = arrays.get("events")
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(H.METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid event shape")


def repository(root, part, readers, pilot):
    previous = T.repository(root, part, readers, pilot)
    recipe = dict(
        previous.recipe,
        format="observed-sites-trial-1",
        methods=list(H.METHODS),
        values=list(EVENTS),
        delta_m=H.HEIGHT,
        sites=S.identity(),
        archive=digest(Path(__file__).read_bytes()),
        trial=digest(Path(H.__file__).read_bytes()),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, readers, pilot):
    src = repository(root, part, readers, pilot)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row), arrays["events"]
        ):
            raise ValueError("different scene or outcome")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = T.arguments()
    p.add_argument("parts", nargs="+", choices=PARTS)
    args = p.parse_args()
    readers = T.L.readers(args)
    for part in args.parts:
        src = repository(args.root, part, readers, args.pilot)
        key = src.publish(
            lambda i: run(part, i, readers, args.pilot),
            verify=args.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        if load(args.root, part, readers, args.pilot)[1] != key:
            raise ValueError("different inventory")
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
