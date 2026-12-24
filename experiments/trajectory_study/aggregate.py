"""Recheck the logged tracking outcomes independently and compare by course."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_dynamics.episodes import BLOCK
from rover_dynamics.scores import wrapped, paired, distribution
from rover_replay.records import canonical, digest, seal
from .planner import VISUAL
from .route import MOVING, MAX_SPEED, Route
from .simulate import TICKS
from .trials import ARMS, SPLITS, inventory, read

BINARY = ("success", "held", "body_contact", "settled")
MEASURES = (
    "mean_m",
    "end_m",
    "mean_yaw_rad",
    "end_yaw_rad",
    "variation_mps",
    "peak_delta_mps",
    "peak_tilt_rad",
    "success",
    "held",
)
CONTRASTS = (
    ("paired", "adaptive"),
    ("paired", "identified"),
    ("paired", "height"),
    ("paired", "ordinary"),
    ("height", "adaptive"),
    ("ordinary", "adaptive"),
    ("ordinary", "height"),
    ("adaptive", "identified"),
    ("adaptive", "sampling"),
    ("adaptive", "kinematic"),
    ("identified", "kinematic"),
    *((arm, "feedback") for arm in ARMS if arm != "feedback"),
)


def verify_record(record, poses, target, controls):
    """Rebuild all path and command statistics from the raw arrays."""
    values = record["metrics"]
    tick = record["hold_tick"]
    if (
        tick is not None
        and (type(tick) is not int or not 1 <= tick <= TICKS)
        or (tick is None) != (record["reason"] == "")
        or record["reason"] not in ("", "contact", "tilt")
        or values["held"] != (tick is not None)
        or (tick is not None and controls[tick:].any())
        or np.max(abs(controls)) > MAX_SPEED + 1e-6
        or controls[MOVING * BLOCK :].any()
    ):
        raise ValueError("command or hold record")
    switches = np.flatnonzero((controls[1:] != controls[:-1]).any(axis=1)) + 1
    if any(k % BLOCK and k != tick for k in switches):
        raise ValueError("unplanned action between samples")
    commands = controls[::BLOCK].astype(float)
    dv = np.diff(commands, axis=0, prepend=np.zeros((1, 2)))
    delta = poses[1:] - target[1:]
    pos = np.linalg.norm(delta[:, :2], axis=1)
    angle = np.abs(wrapped(delta[:, 2]))
    check = dict(
        mean_m=pos.mean(),
        rmse_m=np.sqrt(np.mean(pos**2)),
        worst_m=pos.max(),
        end_m=pos[-1],
        mean_yaw_rad=angle.mean(),
        end_yaw_rad=angle[-1],
        variation_mps=abs(dv).sum() / 2,
        peak_delta_mps=abs(dv).max(),
        peak_request_mps=abs(commands).max(),
    )
    if any(
        not np.isclose(values[k], v, atol=1e-12, rtol=1e-12) for k, v in check.items()
    ):
        raise ValueError("state or command statistics do not reproduce")
    stable = values["end_speed_mps"] <= 0.025 and values["end_turn_radps"] <= 0.04
    if (
        any(type(values[k]) is not bool for k in BINARY)
        or values["settled"] != stable
        or values["success"]
        != bool(tick is None and stable and pos[-1] <= 0.08 and angle[-1] <= 0.08)
    ):
        raise ValueError("terminal score")


def rows(root, split):
    spec, blocks, identity = inventory(root, split)
    output = []
    for part in blocks:
        records, raw = read(root, split, part)
        for i, row in enumerate(records):
            route = Route(**row["reference"])
            target = route.sample(np.arange(TICKS + 1) / BLOCK)[0]
            if not np.array_equal(target, raw["reference"][i]):
                raise ValueError("reference path")
            for j, name in enumerate(ARMS):
                verify_record(
                    row["arms"][name], raw["poses"][i, j], target, raw["commands"][i, j]
                )
            output.append(row)
    return spec, identity, output


def pairing(reference, variant, split):
    """All sensors except disparity should be identical in the camera-only shift."""
    if not variant or len(variant) > len(reference):
        raise ValueError("unpaired intervention")
    for first, next_row in zip(reference, variant):
        if any(first[k] != next_row[k] for k in ("index", "reference", "patches")):
            raise ValueError("inconsistent tracking task")
        if split == "poor_view":
            for name in ARMS:
                if name not in VISUAL and first["arms"][name] != next_row["arms"][name]:
                    raise ValueError(f"camera intervention changed {name}")


def table(records, arm):
    values = [r["arms"][arm]["metrics"] for r in records]
    keys = sorted(values[0])
    if any(sorted(v) != keys for v in values):
        raise ValueError("inconsistent measures")
    return {k: np.array([a[k] for a in values]) for k in keys}


def outcomes(data):
    metrics = {}
    for name, v in data.items():
        if name in BINARY:
            metrics[name] = dict(count=int(v.sum()), n=len(v), fraction=float(v.mean()))
        else:
            metrics[name] = distribution(v)
    return metrics


def compare(left, right):
    return paired({k: left[k] for k in MEASURES}, {k: right[k] for k in MEASURES})


def describe(records):
    arrays = {k: table(records, k) for k in ARMS}
    return dict(
        n=len(records),
        no_obstacles=sum(r["patches"] == 0 for r in records),
        arms={k: outcomes(v) for k, v in arrays.items()},
        comparisons={
            a + "_vs_" + b: compare(arrays[a], arrays[b]) for a, b in CONTRASTS
        },
        stops={
            k: [
                dict(
                    index=r["index"],
                    reason=r["arms"][k]["reason"],
                    tick=r["arms"][k]["hold_tick"],
                )
                for r in records
                if r["arms"][k]["hold_tick"] is not None
            ]
            for k in ARMS
        },
        failed={k: np.flatnonzero(~v["success"]).tolist() for k, v in arrays.items()},
    )


def report(root):
    shared = ref = None
    scores = {}
    for name, n in SPLITS.items():
        spec, identity, records = rows(root, name)
        common = {k: v for k, v in spec.items() if k not in ("split", "count", "chunk")}
        if shared is None:
            shared = common
            ref = records
        if common != shared or spec["count"] != n:
            raise ValueError("panel settings or sizes")
        result = describe(records)
        result["manifest"] = identity
        if name != "test":
            pairing(ref, records, name)
            result["vs_matched_test"] = {
                k: compare(table(records, k), table(ref[:n], k)) for k in ARMS
            }
        scores[name] = result
    return dict(scope="isolated-controller-trials", common=shared, results=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = canonical(report(a.root)) + b"\n"
    if a.verify:
        if a.output.read_bytes() != raw:
            raise ValueError("tracking summary changed")
    else:
        seal(a.output, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
