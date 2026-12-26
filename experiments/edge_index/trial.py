"""Audit coherent one-pixel uncertainty on frozen synthetic peripheral packets."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from edge_witness import trial as A, source as X, support as P, reader as Y
from rover_replay.records import canonical, digest
from study_io.blocks import Archive
from . import ambiguity as B

T = A.T
MIXED = ((1, 0), (0, -1))
EXTRA = {
    mode + "_" + kind: (kind, offset)
    for kind in ("moved", "common")
    for mode, offset in (
        ("mixed", MIXED),
        ("opposite", ((-1, 0), (0, 1))),
        ("diagonal", ((1, 1), (-1, -1))),
        ("double", ((2, 0), (2, 0))),
    )
}
for kind in ("small_common", "skirt_moved", "skirt_common"):
    EXTRA["mixed_" + kind] = kind, MIXED
CASES = (*A.CASES, *EXTRA)


def original(key):
    return A.CASES[EXTRA[key][0] if key in EXTRA else key]


def selection(plan):
    # Recreate only this width, with a union of all added angular samples.
    parts = [plan.pixels]
    for shift in X.SHIFTS:
        parts.append(X.alter(plan.pixels, plan.width, shift)[1])
    for _, pair in EXTRA.values():
        parts.append(B.address(plan.pixels, plan.width, pair)[1])
    pixels = np.unique(np.concatenate(parts))
    P.validate(pixels, plan.width)
    return pixels


def generate(part, central, inputs, plan, pilot):
    item, run, obs = A.reconstruct(part, central, inputs, pilot)
    pixels = selection(plan)
    draws = X.noise(pixels, item.seed, item.style)
    archive = {}
    for tag, window, eyes in X.streams(run.sim, obs.window, inputs.cameras):
        archive[tag], _ = X.expose(run.sim.model, window, eyes, pixels, draws)
    return X.Archive(pixels, archive, {})


def sample(archive, plan, key):
    case = original(key)
    if key in A.CASES:
        return A.sample(archive, plan, case)
    columns, pixels = B.address(plan.pixels, plan.width, EXTRA[key][1])
    where = np.searchsorted(archive.pixels, pixels)
    if np.any(where >= len(archive.pixels)) or np.any(archive.pixels[where] != pixels):
        raise ValueError("unmeasured angular sample")
    depth = np.full((P.BURST, len(plan.pixels)), np.nan, np.float32)
    depth[:, columns] = archive.depths[case.stream][:, where]
    return depth


def compare(central, earlier, bank, archive):
    times = central["measurements"][T.S.RAW]["timestamps"]
    result = {}
    for key in CASES:
        proposed, vote = A.proposal(central, original(key))
        depth = sample(archive, bank.plan, key)
        packet = Y.packet(times, bank.plan, depth, proposed, vote)
        identity = digest(canonical(packet) + b"\n")
        control = dict(packet=identity, **Y.assess(bank.plan, depth, proposed, vote))
        if key in A.CASES and control != earlier["observations"][key][str(P.PRIMARY)]:
            raise ValueError("changed original packet or decision")
        reading = B.assess(bank, depth, proposed, vote)
        B.verify(reading["evidence"], control, len(bank.plan.pixels))
        result[key] = dict(
            **reading,
            packet=identity,
            extra=control if key in EXTRA else None,
        )
    return result


def evaluate(part, central, earlier, inputs, bank, pilot):
    archive = None
    observations = {}
    if central["observed"]:
        archive = generate(part, central, inputs, bank.plan, pilot)
        observations = compare(central, earlier, bank, archive)
    return dict(
        index=central["index"],
        original=digest(canonical(earlier)),
        observations=observations,
        seal=digest(canonical(observations)),
    ), archive


def vector(central, earlier, row, bank):
    values = np.zeros((len(CASES), len(B.VETOES)), bool)
    records = row["observations"]
    if (
        central["index"] != row["index"]
        or earlier["original"] != digest(canonical(central))
        or row["original"] != digest(canonical(earlier))
        or set(records) != (set(CASES) if central["observed"] else set())
        or row["seal"] != digest(canonical(records))
    ):
        raise ValueError("different recorded observation")
    if not records:
        return dict(withdraw=values)
    for j, key in enumerate(CASES):
        record = records[key]
        proposed, vote = A.proposal(central, original(key))
        if (record["extra"] is not None) != (key in EXTRA):
            raise ValueError("different intervention")
        if key in EXTRA:
            control = record["extra"]
            if Y.answer(control["evidence"], vote) != control["withdraw"]:
                raise ValueError("changed geometric control")
        else:
            control = earlier["observations"][key][str(P.PRIMARY)]
        expected = B.verify(record["evidence"], control, len(bank.plan.pixels))
        if (
            control["packet"] != record["packet"]
            or len(record["packet"]) != 64
            or Y.active(proposed, vote) != (record["evidence"] is not None)
            or record["withdraw"] != expected
        ):
            raise ValueError("different measured decision")
        values[j] = [expected[name] for name in B.VETOES]
    return dict(withdraw=values)


def repository(folder, part, earlier, pilot):
    sizes = T.G.PILOT_SIZES if pilot else T.G.SIZES
    recipe = dict(
        format="bounded-angular-study-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        groups=sizes[part],
        chunk=4 if pilot else 8,
        previous=earlier,
        width=P.PRIMARY,
        cases=list(CASES),
        methods=list(B.VETOES),
        sources=T.G.code(B, A, X, Y, P),
        trial=digest(Path(__file__).read_bytes()),
    )

    def validate(arrays, n):
        if (
            set(arrays) != {"withdraw"}
            or arrays["withdraw"].dtype != bool
            or arrays["withdraw"].shape != (n, len(CASES), len(B.VETOES))
        ):
            raise ValueError("invalid angular control summary")

    return Archive(folder / part, recipe, validate)


def load(folder, part, identity, central, earlier, bank, pilot):
    db = repository(folder, part, identity, pilot)
    rows = []
    for previous, source, (row, arrays) in zip(
        central, earlier, db.read(), strict=True
    ):
        expected = vector(previous, source, row, bank)
        if not np.array_equal(arrays["withdraw"], expected["withdraw"]):
            raise ValueError("different assignments on replay")
        rows.append(row)
    return rows, db.inventory()[1]


def previous(args, part, inputs):
    central, identity = T.load(args.root, part, inputs.static, args.pilot)
    earlier, archive = A.load(args.output, part, identity, central, inputs, args.pilot)
    return central, earlier, archive


def arguments(p):
    A.arguments(p)
    p.add_argument("archive", type=Path, help="new indexing audit folder")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=T.G.TEST)
    args = p.parse_args()
    cv.setNumThreads(1)
    inputs = A.Inputs.load(args.model, args.pilot)
    bank = B.Bank.build(inputs.cameras, inputs.plans[P.PRIMARY])

    def produce(i):
        row, _ = evaluate(part, central[i], earlier[i], inputs, bank, args.pilot)
        return row, vector(central[i], earlier[i], row, bank)

    for part in args.parts:
        central, earlier, identity = previous(args, part, inputs)
        db = repository(args.archive, part, identity, args.pilot)
        receipt = db.publish(
            produce,
            verify=args.verify,
            progress=lambda n, t: print(part, n, len(central), round(t, 1), flush=True),
        )
        rows, check = load(
            args.archive, part, identity, central, earlier, bank, args.pilot
        )
        if receipt != check:
            raise ValueError("different bounded audit")
        print(part, len(rows), check)


if __name__ == "__main__":
    main()
