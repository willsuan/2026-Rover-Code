"""Score departure, trajectory evidence and each preassigned wait separately."""

from __future__ import annotations
from pathlib import Path
from dataclasses import asdict
import argparse
import math
from collections import Counter

import numpy as np

from rover_dynamics.scores import paired
from rover_replay.records import digest, parse, canonical, seal
from post_approach import score as previous, arrival, mission
from corridor_study.choice import Settings
from . import archive, approach as A

COUNTS = (
    "success",
    "indicated",
    "physical",
    "incorrect",
    "remaining",
    "declined",
    "unsettled",
    "strike",
    "too_near",
    "too_far",
    "range_error",
    "wrong_axis",
    "held",
    "rotated",
    "previous",
)
PAIRS = (
    ("centered", "map"),
    ("close", "sight"),
    ("buffered", "close"),
    ("buffered", "centered"),
    ("sight", "map"),
)


def recover(saved):
    ref = saved["request"]
    req = arrival.Request(**{**ref, "map_xy": tuple(ref["map_xy"])})
    h = saved["hint"]
    hint = arrival.Hint(
        req,
        h["ready_ms"],
        h["expires_ms"],
        tuple(h["xy"]) if h["xy"] else None,
        h["reason"],
    )
    start = mission.Start(req, hint, tuple(saved["receipts"]))
    if canonical(asdict(start)) != canonical(saved) or len(set(start.receipts)) != 3:
        raise ValueError("early evidence")
    return A.Survey(start)


def checked(row, arrays, recipe):
    c, scene = A.exercise(recipe["seed"], recipe["part"], row["index"])
    if (
        row["reference"] != asdict(c.route)
        or canonical(row["scene"]) != canonical(asdict(scene))
        or set(row["arms"]) != set(A.ARMS)
    ):
        raise ValueError("mission identity")
    start = recover(row["survey"])
    result = {}
    for j, name in enumerate(A.ARMS):
        act = row["arms"][name]
        raw = {k: v[j] for k, v in arrays.items()}
        base = A.cut(raw, A.TICKS)
        cfg = A.configuration(Settings(**recipe["settings"]), name)
        rotated, _ = previous.validate_route(c, scene, start, name, act, base, cfg)
        initial = previous.validate_drive(act["summary"], base)
        decline = act["summary"]["declined"]
        challenge = start.associate(name, scene)
        change = math.dist(raw["pose"][A.TICKS, :2], raw["pose"][-1, :2])
        if change != act["extra_m"] or set(act["checks"]) != set(A.WAIT):
            raise ValueError("stop timing metadata")
        used = set()
        values = {}
        for label, n in A.WAIT.items():
            data = act["checks"][label]
            local, portion, event = A.at(challenge, raw, n)
            held = event or decline
            if label == "base" and initial != held:
                raise ValueError("hold mismatch")
            evidence = data["evidence"]
            obs = evidence["check"]
            images = evidence["shots"]
            if len(images) != 3 or len(set(images)) != 3 or set(images) & used:
                raise ValueError("stop exposures")
            used.update(images)
            if not obs["reason"] and (
                held
                or obs["seen"] != 3
                or obs["near_m"] < arrival.TOO_NEAR
                or obs["far_m"] > arrival.TOO_FAR
                or obs["expires_ms"] <= local.request.stop_ms + mission.DELAY
                or math.dist(obs["xy"], local.request.map_xy) > 0.36
                or (
                    local.request.prior
                    and math.dist(obs["xy"], local.request.prior) > 0.095
                )
            ):
                raise ValueError("unsupported arrival")
            x = A.classify(c, local, name, portion, held, evidence)
            if canonical(x) != canonical(data["outcome"]):
                raise ValueError("invalid terminal outcome")
            score = x["score"]
            values[label] = dict(
                **score,
                remaining=x["remaining"],
                declined=decline,
                held=held,
                rotated=rotated,
                unsettled=not score["stable"],
                previous=x["previous"]["success"],
                speed=x["speed"],
                turn=x["turn"],
                reason=obs["reason"] or "accepted",
                hold_reason="late_incident"
                if event and not initial
                else act["summary"]["hold_reason"],
                extra_m=change,
                index=row["index"],
            )
        result[name] = values
    return result


def details(rows):
    active = [r for r in rows if not r["declined"]]
    return dict(
        n=len(rows),
        **{k: sum(int(r[k]) for r in rows) for k in COUNTS},
        reasons=dict(Counter(r["reason"] for r in active)),
        holds=dict(Counter(r["hold_reason"] for r in rows if r["held"])),
        extra_m=previous.describe(r["extra_m"] for r in active),
        speed=previous.describe(r["speed"] for r in active),
        turn=previous.describe(r["turn"] for r in active),
        axis_m=previous.describe(r["error_m"] for r in active),
        errors=[r for r in rows if r["incorrect"]],
    )


def diff(a, b):
    def cols(r):
        return {k: np.array([v[k] for v in r], dtype=bool) for k in COUNTS}

    if len(a) < 2 or [r["index"] for r in a] != [r["index"] for r in b]:
        raise ValueError("matched course order")
    x, y = cols(a), cols(b)
    return dict(
        **paired(x, y),
        only_first={k: int((x[k] & ~y[k]).sum()) for k in COUNTS},
        only_second={k: int((y[k] & ~x[k]).sum()) for k in COUNTS},
    )


def compare(rows):
    values = {a: {w: [r[a][w] for r in rows] for w in A.WAIT} for a in A.ARMS}
    return dict(
        n=len(rows),
        arms={k: {w: details(v[w]) for w in A.WAIT} for k, v in values.items()},
        longer_minus_base={k: diff(v["longer"], v["base"]) for k, v in values.items()},
        comparisons={
            a + "_minus_" + b: diff(values[a]["longer"], values[b]["longer"])
            for a, b in PAIRS
        },
    )


def run(root, out, *, verify=False, pilot=False, progress=None):
    parts = {}
    models = None
    for k, n in archive.SIZES.items():
        src = archive.source(root, k)
        if src.recipe["seed"] != (744629 if pilot else archive.SEED) or src.recipe[
            "groups"
        ] != (2 if pilot else n):
            raise ValueError("terminal cohort")
        if models is None:
            models = src.recipe["models"]
        if models != src.recipe["models"]:
            raise ValueError("terminal weights")
        results = []
        for row, raw in src.read():
            results.append(checked(row, raw, src.recipe))
            if progress and len(results) % 32 == 0:
                progress(f"{k} {len(results)}/{n}")
        parts[k] = dict(source=src.inventory()[1], **compare(results))
    info = dict(
        format="terminal-score-1",
        scope="synthetic",
        pilot=pilot,
        parts=parts,
        code=digest(Path(__file__).read_bytes()),
        base=digest(Path(previous.__file__).read_bytes()),
    )
    blob = canonical(info) + b"\n"
    if verify:
        stored = out.read_bytes()
        if parse(stored) != info or stored != blob:
            raise ValueError("terminal comparison changed")
    else:
        seal(out, blob)
    return digest(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))
