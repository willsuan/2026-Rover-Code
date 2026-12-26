"""Export a measured indexing comparison, including an adverse case."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
from optical_release.reader import save
from rover_replay.records import canonical
from static_witness.demo import intervention

from . import ambiguity as B, reader, trial as R


def select(central, rows):
    candidates = {"recovery": [], "failure": []}
    for previous, row in zip(central, rows, strict=True):
        if not row["observations"]:
            continue
        truth = previous["measurements"][R.T.S.RAW]["truth"]
        if not truth or not truth["settled"]:
            continue

        def result(key):
            return row["observations"][key]["withdraw"]

        def history(name):
            return previous["observed"][name]["methods"]["history"]

        moved = result("mixed_moved")
        margin = abs(truth["distance_mm"] - 5)
        true = truth["hit"] and history("moved")["state"] == "confirmed"
        if moved["grouped"] and not moved["bounded"]:
            candidates["recovery"].append(
                (
                    (true, not moved["strict_bounded"], margin),
                    row["index"],
                    (
                        "moved",
                        "mixed_moved",
                        "opposite_moved",
                        "diagonal_moved",
                        "double_moved",
                    ),
                )
            )
        outline = result("skirt_common")
        false = not truth["hit"] and history("common")["state"] == "confirmed"
        if history("common")["reason"] == "accepted" and not outline["bounded"]:
            candidates["failure"].append(
                (
                    (
                        false,
                        not outline["strict_bounded"],
                        result("common")["bounded"],
                        margin,
                    ),
                    row["index"],
                    (
                        "common",
                        "mixed_common",
                        "skirt_common",
                        "mixed_skirt_common",
                        "small_common",
                    ),
                )
            )
    for name, entries in candidates.items():
        if entries:
            _, index, keys = max(entries, key=lambda e: e[0])
            yield name, index, keys
    if not any(candidates.values()):
        index = next(r["index"] for r in rows if r["observations"])
        yield "observed", index, ("mixed_moved", "common", "skirt_common")


def export(folder, key, central, expected, bank, archive, verify):
    case = R.original(key)
    candidate, prior = R.A.proposal(central, case)
    times = central["measurements"][R.T.S.RAW]["timestamps"]
    depth = R.sample(archive, bank.plan, key)
    packet = R.Y.packet(times, bank.plan, depth, candidate, prior)
    path = folder / key
    save(path / "packet.json", canonical(packet) + b"\n", verify)
    save(path / "pixels.i32", bank.plan.pixels.astype("<i4").tobytes(), verify)
    save(path / "depth.f32", depth.astype("<f4").tobytes(), verify)
    result = reader.review(path, bank)
    record = expected["observations"][key]
    if (
        result["packet_sha256"] != record["packet"]
        or result["evidence"] != record["evidence"]
        or result["withdraw"] != record["withdraw"]
    ):
        raise ValueError("different bounded packet")
    identity = save(path / "decision.json", canonical(result) + b"\n", verify)
    fault = R.EXTRA[key][1] if key in R.EXTRA else ((0, 0), (0, 0))
    angle = R.T.F.LARGE if case.central == "moved" else -R.T.F.LARGE
    return dict(
        history=central["observed"][case.central]["methods"]["history"],
        central_intervention=intervention(case.central),
        outline_yaw_rad=angle if case.stream.startswith("skirt_") else 0.0,
        actual_index_offset=fault,
        decision=result,
        decision_sha256=identity,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    R.arguments(parser)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--part", choices=("matched", "appearance"), default="matched")
    a = parser.parse_args()
    cv.setNumThreads(1)
    inputs = R.A.Inputs.load(a.model, a.pilot)
    bank = B.Bank.build(inputs.cameras, inputs.plans[R.P.PRIMARY])
    previous, earlier, identity = R.previous(a, a.part, inputs)
    rows, receipt = R.load(
        a.archive, a.part, identity, previous, earlier, bank, a.pilot
    )
    examples = {}
    for name, i, keys in select(previous, rows):
        central = previous[i]
        replay, data = R.evaluate(a.part, central, earlier[i], inputs, bank, a.pilot)
        if canonical(replay) != canonical(rows[i]):
            raise ValueError("different replayed assignment table")
        measured = central["measurements"][R.T.S.RAW]
        records = {
            key: export(a.folder / name, key, central, replay, bank, data, a.verify)
            for key in keys
        }
        examples[name] = dict(
            part=a.part,
            index=i,
            original=rows[i]["original"],
            transfer=measured["transfer"],
            truth=measured["truth"],
            marker_mm=central["plan"]["marker_mm"],
            observations=records,
        )
        print(name, a.part, i)
    output = dict(
        format="bounded-angular-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        survey=R.Y.ISSUED,
        source=receipt,
        groups_required=R.P.GROUPS,
        width=bank.plan.width,
        examples=examples,
    )
    print(save(a.folder / "examples.json", canonical(output) + b"\n", a.verify))


if __name__ == "__main__":
    main()
