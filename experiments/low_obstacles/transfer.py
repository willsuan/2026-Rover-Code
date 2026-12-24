"""Cross-check captured decisions before joining vetoes to the transfer evidence."""

from __future__ import annotations
import argparse
import io
import math
from pathlib import Path
import cv2
import numpy as np
from rover_replay.records import canonical, digest
from grasp_revisit import recording as R, archive as A
from study_io import blocks
from . import policy as P, screen as S

VALUES = ("attempt", "verified", "contact", "wrong", "slip", "alternate")
METHODS = ("adaptive", *P.ARMS)


def reproduce(item, models, record):
    """Bind the same observed action to the parent dynamics and witness ledger."""
    spec, payload = item.images()
    if digest(canonical(spec)) != record["capture"] or spec["sha256"] != digest(
        payload
    ):
        raise ValueError("changed capture")
    with np.load(io.BytesIO(payload), allow_pickle=False) as images:
        receipt = R.prepare(spec, images["rgb"], images["depth"])
    if receipt.missing != record["missing"]:
        raise ValueError("changed missing fraction")
    decisions = R.compare(receipt, models)
    for tag, c in decisions.items():
        original = record["outcomes"][tag]
        observed = R.describe(c)
        if canonical({k: original[k] for k in observed}) != canonical(observed) or (
            original["selected"] != (c.choice.pick is not None)
        ):
            raise ValueError("changed inspection")
        # Also check the continuous offset and the placement turn when the
        # source supplied a mechanical trial. RGB-D inputs, code and models
        # are pinned separately in the two parent manifests.
        if c.proposed and item.label == "pick":
            q = c.choice.pick
            k = q.chosen
            dx, dy = np.subtract(k.point[:2], q.anchor.point[:2])
            offset = float(dx * math.cos(k.angle) + dy * math.sin(k.angle))
            if (
                offset != original["shift_m"]
                or c.landing.turn_rad != original["turn_rad"]
            ):
                raise ValueError("changed transfer pose")
    return receipt, decisions


def reductions(result, outcomes):
    names = result["retained"]
    if set(names) != set(P.ARMS):
        raise ValueError("incomplete comparison")
    base = outcomes["adaptive"]
    rows = []
    for tag in METHODS:
        name = tag if tag == "adaptive" else names[tag]
        if name is None:
            rows.append([0] * len(VALUES))
            continue
        if name != "adaptive":
            coarse = "current" if base["frames"] == 5 else "longer"
            if (
                name != coarse
                or not tag.endswith("_alternate")
                or result["status"][tag.removesuffix("_alternate")] != "veto"
            ):
                raise ValueError("invalid substitute")
        u = outcomes[name]
        if tag != "adaptive" and (
            not base["proposed"] or not u["proposed"] or base["frames"] != u["frames"]
        ):
            raise ValueError("unavailable transfer")
        rows.append(
            [
                u["proposed"],
                u["verified"],
                u["unintended_contact"],
                u["wrong_tool"],
                u.get("reason") == "lost_grip",
                name != "adaptive",
            ]
        )
    return np.array(rows, "u1")


def validate(x, n):
    if set(x) != {"events"}:
        raise ValueError("unknown events")
    z = x["events"]
    if (
        z.shape != (n, len(METHODS), len(VALUES))
        or z.dtype != np.uint8
        or z.max() > 1
        or np.any(z[:, 1:, 0] > z[:, :1, 0])
        or np.any(z[:, :, 1] > z[:, :, 0])
        or np.any(z[:, :, 1] & z[:, :, 2:5].any(2))
    ):
        raise ValueError("inconsistent results")


def repository(root, parent, part, models, rule, *, pilot):
    records, key = A.load(parent, part, models, pilot=pilot)
    recipe = dict(
        format="low-transfer-1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        source=key,
        inspection={
            **S.parameters(),
            "policy": digest(Path(P.__file__).read_bytes()),
            "transfer": digest(Path(__file__).read_bytes()),
        },
        models=models.profiles,
        threshold=rule.key,
        groups=len(records),
        chunk=3 if pilot else 12,
        methods=list(METHODS),
        values=list(VALUES),
    )
    return blocks.Archive(root / part, recipe, validate), records


def produce(root, parent, part, models, rule, *, pilot, verify):
    archive, records = repository(root, parent, part, models, rule, pilot=pilot)
    items = tuple(A.jobs(part, pilot))

    def generate(i):
        row = records[i]
        rec, choices = reproduce(items[i], models, row)
        review = P.review(rule, rec, choices)
        return dict(index=i, capture=row["capture"], review=review), dict(
            events=reductions(review, row["outcomes"])
        )

    return archive.publish(
        generate,
        verify=verify,
        progress=lambda j, t: print(part, j, len(items), round(t, 2), flush=True),
    )


def load(root, parent, part, models, rule, *, pilot):
    archive, records = repository(root, parent, part, models, rule, pilot=pilot)
    rows = []
    for ref, (row, x) in zip(records, archive.read(), strict=True):
        if ref["capture"] != row["capture"] or not np.array_equal(
            reductions(row["review"], ref["outcomes"]), x["events"]
        ):
            raise ValueError("wrong observation or transfer evidence")
        rows.append((ref["scene"], row["review"], x["events"]))
    return rows, archive.inventory()[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("head", "surface", "models", "threshold", "parent", "root"):
        p.add_argument(field, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    return p


def inputs(args):
    cv2.setNumThreads(1)
    models = R.Models.load(args.head, args.surface)
    rule = S.Rule.load(args.models, args.threshold, pilot=args.pilot)
    return args.root, args.parent, models, rule


def main():
    p = arguments()
    p.add_argument("parts", choices=A.PARTS, nargs="+")
    a = p.parse_args()
    root, parent, models, rule = inputs(a)
    for k in a.parts:
        key = produce(root, parent, k, models, rule, pilot=a.pilot, verify=a.verify)
        if key != load(root, parent, k, models, rule, pilot=a.pilot)[1]:
            raise ValueError("changed replay")
        print(k, key, flush=True)


if __name__ == "__main__":
    main()
