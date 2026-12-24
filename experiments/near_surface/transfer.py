"""Evaluate each landing change with the original free-load simulator."""

from __future__ import annotations
from dataclasses import asdict, replace
from pathlib import Path
import io
import numpy as np
from rover_replay.records import digest, canonical, natural
from study_io.blocks import Archive
from grasp_revisit import trial as T, archive as previous, recording as R
from grip_search import archive as old
from . import landing as L

SMALL = ("small0", "small1")
SIZES = dict(small0=360, small1=360, stress=384, solid=432, negative=432)
EVENTS = (*old.FIELDS, "changed", "lost")


def fixture(part, i, pilot):
    if part not in SIZES:
        raise ValueError("unknown transfer")
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (84615000 if pilot else 84538000) + 2000 * list(SIZES).index(part) + i
    style = T.scene.DISTORTIONS[i % 6]
    if part in SMALL:
        return old.Small(seed, "low", style)
    if part == "negative":
        label = T.WRONG[(i if pilot else i // 6) % len(T.WRONG)]
        return T.Scene(
            seed, T.barriers.CASES[(i // 6 + i % 6 + i // 72) % 6], style, label
        )
    cases = T.SHIFTS if part == "stress" else T.barriers.CASES
    return T.Scene(seed, cases[((i + i // 6) if pilot else i // 6) % len(cases)], style)


def action(d):
    if not d.proposed:
        return None
    return d.choice.pick, d.landing.offset_m, d.landing.turn_rad


def physics(item, decisions):
    # Counts summarize the evidence, not the motion. Remove these two fields
    # only while identifying identical physical actions, then retain them on
    # every individual decision. Keep actual landing offsets and wrist turns.
    normalized = {}
    for k, d in decisions.items():
        if d.proposed:
            normalized[k] = replace(
                d, landing=replace(d.landing, obstacles=0, tested=1)
            )
        else:
            normalized[k] = d
        if action(normalized[k]) != action(d):
            raise ValueError("rollout identity")
    rows = T.score(item, normalized, profile=previous.PROFILE)
    parent = action(decisions["first"])
    for k, d in decisions.items():
        row = rows[k]
        row["landing"] = R.describe(d)["landing"]
        v = action(d)
        row["landing_xy"] = list(v[1]) if v else None
        row["turn_rad"] = v[2] if v else None
        row["changed"] = bool(v is not None and v != parent)
        row["lost"] = row.get("reason") == "lost_grip"
    return rows


def run(part, i, readers, pilot):
    item = fixture(part, i, pilot)
    spec, payload = item.images()
    if digest(payload) != spec["sha256"]:
        raise ValueError("different capture")
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        choices = L.inspect(spec, z["rgb"], z["depth"], *readers)
    outcomes = physics(item, choices.decisions)
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        stage=choices.stage,
        initial_selection=choices.initial_selection,
        parent=choices.parent,
        cells=choices.cells,
        veto=choices.veto,
        outcomes=outcomes,
    )
    return row, dict(events=vector(row))


def vector(row):
    values = row["outcomes"]
    result = []
    stage = row["stage"]
    if set(values) != set(L.METHODS) or stage not in (
        "parent_declined",
        "unsupported",
        "observed",
    ):
        raise ValueError("bad placement record")
    parent = values["first"]
    negative = row["scene"]["label"] != "pick"
    keys = set(L.S.METHODS) if stage == "observed" else set()
    if (
        set(row["veto"]) != keys
        or set(row["cells"]) != keys
        or (stage == "parent_declined") == parent["proposed"]
        or type(row["initial_selection"]) is not bool
        or (parent["proposed"] and not row["initial_selection"])
        or any(type(v) is not bool for v in row["veto"].values())
        or any(
            type(t) is not int or t < 0 or t > L.M.REGION.sum()
            for t in row["cells"].values()
        )
    ):
        raise ValueError("detector stage mismatch")
    for tag in keys:
        landing, both = values[tag], values[tag + "_both"]
        if both["proposed"] != (landing["proposed"] and not row["veto"][tag]) or (
            both["proposed"] and both != landing
        ):
            raise ValueError("pickup decision differs")
    repeated = {}
    for k in L.METHODS:
        x = values[k]
        attempted = x["proposed"]
        simulated = attempted and not negative
        if (
            any(type(x[q]) is not bool for q in EVENTS)
            or x["frames"] != parent["frames"]
            or x["frames"] not in (5, 9)
            or x["wrong_tool"] != (x["selected"] and negative)
            or attempted
            and (
                not x["selected"]
                or not parent["proposed"]
                or x["proposal"] != parent["proposal"]
            )
            or (k in (*L.S.METHODS, *L.BOTH) and attempted and stage != "observed")
            or x["lost"] != (x.get("reason") == "lost_grip")
            or x["changed"]
            != (
                attempted
                and (
                    x["landing_xy"] != parent["landing_xy"]
                    or x["turn_rad"] != parent["turn_rad"]
                )
            )
            or x["unintended_contact"] != (x.get("obstacle_hit") is not None)
            or simulated != ("transfer" in x)
            or not simulated
            and (x["mechanical"] or x["lost"] or x["unintended_contact"])
            or x["verified"]
            and (
                not simulated
                or not x["mechanical"]
                or x["visible"] is not True
                or x["lost"]
                or x["unintended_contact"]
                or x["physical"] != "verified"
                or x["witness"] != "verified"
            )
        ):
            raise ValueError("inconsistent transfer")
        if attempted:
            if (
                x["turn_rad"] not in L.TURNS
                or len(x["landing_xy"]) != 2
                or not np.isfinite(x["landing_xy"]).all()
                or np.linalg.norm(x["landing_xy"]) > 0.020001
            ):
                raise ValueError("unrecognized landing")
            key = (*x["landing_xy"], x["turn_rad"])
            proof = {q: v for q, v in x.items() if q != "landing"}
            if repeated.setdefault(key, proof) != proof:
                raise ValueError("same motion but different proof")
        result.append([int(x[q]) for q in EVENTS])
    return np.asarray(result, "u1")


def validate(arrays, n):
    y = arrays.get("events")
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(L.METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("bad result array")


def repository(root, part, readers, pilot):
    models, earlier, screen = readers
    cfg = dict(
        format="surface-transfer-1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 12,
        methods=list(L.METHODS),
        values=list(EVENTS),
        models=models.profiles,
        height=earlier.key,
        threshold=screen.key,
        profile=previous.PROFILE.sha256,
        sources=dict(
            physics=previous.code(),
            reader=L.identity(),
            layout=digest(Path(old.__file__).read_bytes()),
            comparison=digest(Path(__file__).read_bytes()),
        ),
        numpy=np.__version__,
        opencv=L.cv.__version__,
        mujoco=old.mujoco.mj_versionString(),
    )
    return Archive(root / part, cfg, validate)


def load(root, name, readers, pilot):
    src = repository(root, name, readers, pilot)
    data = []
    for i, (row, y) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(name, i, pilot)) or not np.array_equal(
            vector(row), y["events"]
        ):
            raise ValueError("different landing action")
        data.append(row)
    return data, src.inventory()[1]


def arguments():
    p = L.arguments()
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    return p


def main():
    p = arguments()
    p.add_argument("parts", nargs="+", choices=SIZES)
    a = p.parse_args()
    readers = L.readers(a, demo=a.pilot)
    for part in a.parts:
        src = repository(a.root, part, readers, a.pilot)
        key = src.publish(
            lambda i: run(part, i, readers, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 2), flush=True
            ),
        )
        if load(a.root, part, readers, a.pilot)[1] != key:
            raise ValueError("different outcome")
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
