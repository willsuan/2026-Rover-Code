"""Read the original blinded packet and test all 25 angular assignments."""

from __future__ import annotations

import argparse
from pathlib import Path

from edge_witness import reader as Y, support as P
from optical_release.reader import save
from rover_replay.records import canonical

from . import ambiguity as B


def prepare():
    cameras, plans = Y.survey()
    return B.Bank.build(cameras, plans[P.PRIMARY])


def decode(folder, bank):
    receipt, (_, depth, candidate, prior) = Y.decode(
        folder, {bank.plan.width: bank.plan}
    )
    return receipt, (bank, depth, candidate, prior)


def review(folder, bank):
    receipt, inputs = decode(folder, bank)
    return dict(
        format="bounded-angular-review-v1",
        scope="synthetic",
        approval=False,
        packet_sha256=receipt,
        offsets=[list(o) for o in B.OFFSETS],
        **B.assess(*inputs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = review(args.packet, prepare())
    print(save(args.output, canonical(result) + b"\n", args.verify))
    print(result["withdraw"])


if __name__ == "__main__":
    main()
