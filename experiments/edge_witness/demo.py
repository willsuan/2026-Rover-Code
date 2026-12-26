"""Export blinded peripheral packets plus a separate evaluation overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release.reader import save
from rover_replay.records import canonical
from static_witness import demo as original

from . import trial as A, reader as Y, support as P

CASES = (
    "common",
    "moved",
    "moving_common",
    "skirt_common",
    "skirt_moved",
    "u_moved",
    "v_moved",
    "blind_common",
)


def pick(central, rows):
    """Prefer one episode with both a useful rejection and a correlated fault."""
    eligible = []
    for previous, row in zip(central, rows, strict=True):
        if not row["observations"]:
            continue
        decision = previous["observed"]["common"]["methods"]
        if decision["history"]["reason"] != "accepted":
            continue
        truth = previous["measurements"][A.T.S.RAW]["truth"]
        if not truth or not truth["settled"]:
            continue

        def held(key, method):
            return row["observations"][key][str(P.PRIMARY)]["withdraw"][method]

        useful = held("common", "grouped")
        fooled = not held("skirt_common", "strict")
        false = not truth["hit"] and decision["history"]["state"] == "confirmed"
        retained = decision["learned"]["reason"] == "accepted"
        genuine = (
            previous["observed"]["moved"]["methods"]["history"]["reason"] == "accepted"
        )
        eligible.append(
            (
                (
                    useful,
                    fooled,
                    false and retained,
                    false,
                    genuine,
                    retained,
                    abs(truth["distance_mm"] - 5.0),
                ),
                row["index"],
            )
        )
    if not eligible:
        raise ValueError("no accepted registration in the requested group")
    return max(eligible)[1]


def overlay(plan, depth, correction):
    """Positive returns in local table coordinates, both poses on the same rays."""
    if correction is None:
        return None
    mask = P.positive(depth, plan.plane)
    xy = plan.xy[mask]
    changed = correction.apply(xy)
    face = plan.side[mask]
    bound = plan.limit[mask]

    def render(points):
        outward = np.einsum("ij,ij->i", points, P.NORMALS[face]) - bound
        tangent = points[np.arange(len(points)), 1 - face // 2]
        return dict(
            xy_mm=points.tolist(),
            outside_mm=outward.tolist(),
            group=P.groups(face, tangent).tolist(),
        )

    return dict(
        pixels=plan.pixels[mask].tolist(),
        side=face.tolist(),
        identity=render(xy),
        candidate=render(changed),
    )


def export(folder, name, central, expected, archive, plans, width, verify):
    case = A.CASES[name]
    plan = plans[width]
    depth = A.sample(archive, plan, case)
    proposed, prior = A.proposal(central, case)
    times = central["measurements"][A.T.S.RAW]["timestamps"]
    packet = Y.packet(times, plan, depth, proposed, prior)
    path = folder / name
    save(path / "pixels.i32", plan.pixels.astype("<i4").tobytes(), verify)
    save(path / "depth.f32", depth.astype("<f4").tobytes(), verify)
    save(path / "packet.json", canonical(packet) + b"\n", verify)
    result = Y.review(path, plans)
    record = expected["observations"][name][str(width)]
    if (
        result["packet_sha256"] != record["packet"]
        or result["evidence"] != record["evidence"]
        or result["withdraw"] != record["withdraw"]
    ):
        raise ValueError("standalone outer check changed a measurement")
    decision = save(path / "decision.json", canonical(result) + b"\n", verify)
    return dict(
        packet=name,
        decision_sha256=decision,
        central=case.central,
        history=central["observed"][case.central]["methods"]["history"],
        measured=result,
        overlay=overlay(plan, depth, proposed),
        sensor_interventions=dict(
            original=original.intervention(case.central),
            outline_yaw_rad=(
                A.T.F.LARGE
                if name == "skirt_moved"
                else -A.T.F.LARGE
                if name == "skirt_common"
                else 0.0
            ),
            outer_offset=case.offset,
            outer_eyes=list(case.eyes),
        ),
    )


def example(folder, part, central, expected, inputs, pilot, width, keys, verify):
    if not expected["observations"]:
        raise ValueError("expected an observed release")
    row, archive = A.evaluate(part, central, inputs, pilot)
    if canonical(row) != canonical(expected):
        raise ValueError("different re-created terminal observation")
    views = {
        name: export(folder, name, central, row, archive, inputs.plans, width, verify)
        for name in keys
    }
    measured = central["measurements"][A.T.S.RAW]
    record = dict(
        format="outer-depth-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        index=central["index"],
        original=row["original"],
        seal=row["seal"],
        transfer=measured["transfer"],
        marker_mm=central["plan"]["marker_mm"],
        truth=measured["truth"],
        width=width,
        survey=Y.ISSUED,
        normal=P.NORMALS.tolist(),
        outside_tolerance_mm=P.TOL_MM,
        group_width_mm=P.GROUP_MM,
        groups_required=P.GROUPS,
        local_origin_m=A.X.I.ORIGIN.tolist(),
        observations=views,
    )
    return save(folder / "example.json", canonical(record) + b"\n", verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    A.arguments(parser)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--part", choices=("matched", "appearance"), default="matched")
    parser.add_argument("--width", type=int, choices=P.WIDTHS, default=P.PRIMARY)
    parser.add_argument("--conditions", nargs="+", choices=A.CASES, default=CASES)
    a = parser.parse_args()
    if len(set(a.conditions)) != len(a.conditions):
        parser.error("duplicate observation")
    cv.setNumThreads(1)
    inputs = A.Inputs.load(a.model, a.pilot)
    previous, identity = A.T.load(a.root, a.part, inputs.static, a.pilot)
    current, _ = A.load(a.output, a.part, identity, previous, inputs, a.pilot)
    i = pick(previous, current) if a.index is None else a.index
    if not 0 <= i < len(current):
        parser.error("expected a study index")
    receipt = example(
        a.folder,
        a.part,
        previous[i],
        current[i],
        inputs,
        a.pilot,
        a.width,
        a.conditions,
        a.verify,
    )
    print(a.part, i, a.width, receipt)


if __name__ == "__main__":
    main()
