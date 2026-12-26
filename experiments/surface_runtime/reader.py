"""Replay the original single static policy with precomputed source evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
from optical_release.reader import save
from rover_replay.records import canonical
from static_witness import single as S

from . import depth as D


class Review(S.optical.Single):
    """Keep the issued optical observer and apply exactly one extra veto."""

    def __init__(self, *args, earlier, receipt, policy, models, **kwargs):
        super().__init__(*args, **kwargs)
        self.earlier = earlier
        self.receipt = receipt
        self.policy = policy
        self.model = models[policy.removeprefix("strict_")]
        self.evidence = None
        self.gate = dict(reason="prior_hold", score=None)

    def accept(self, j, margin=None):
        change = S.Change(**self.frames[j]["change"])
        self.evidence = D.stage(
            self.earlier, self.cameras, self.depth, change, self.receipt
        )
        self.gate = S.R.assess(self.evidence, self.model)
        refusal = S.R.withdraw(
            None, self.gate, strict=self.policy.startswith("strict_")
        )
        return refusal if refusal is not None else super().accept(j, margin)


def assess(earlier, receipt, window, feedback, models, bank, *, policy="learned"):
    if policy not in S.POLICIES:
        raise ValueError("unknown single registration policy")
    measured, diagnostics = S.J.check(feedback, window.clock, window.profile.arm)
    status = diagnostics["history"]
    if status["reason"] != "ok":
        return dict(
            decision=S.withheld(status["reason"]),
            tracking=status,
            evidence=None,
            frames=[],
            solves=0,
            gate=dict(reason="prior_hold", score=None),
        )
    checker = Review(
        *window.inputs,
        measured,
        window.marker,
        window.profile,
        centers=window.centers,
        bank=bank,
        earlier=earlier,
        receipt=receipt,
        policy=policy,
        models=models,
    )
    decision = checker.decide("independent")
    return dict(
        decision=decision,
        tracking=status,
        evidence=checker.evidence,
        gate=checker.gate,
        frames=checker.frames,
        solves=int(checker.solved),
    )


def load(before, after, goal):
    binding, old, window, feedback = S.Y.load(before, after, goal)
    identity, current = S.Y.metadata(after / "static.json")
    if identity != binding:
        raise ValueError("changed camera binding")
    return binding, current["before_sha256"], old, window, feedback


def review(before, after, marker, model, policy, pilot=False, *, cold=False):
    models, model_sha = S.Y.load_model(model, pilot)
    binding, source_sha, earlier, window, feedback = load(before, after, marker)
    prepared = earlier if cold else D.Source.prepare(earlier, source_sha)
    result = assess(
        prepared,
        source_sha,
        window,
        feedback,
        models,
        S.rotation.Bank.build(cache=False),
        policy=policy,
    )
    # Preserve the established single-observer result schema for byte comparison.
    return dict(
        format="static-depth-single-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        method=policy,
        observation_sha256=binding,
        model_sha256=model_sha,
        marker_mm=window.marker.tolist(),
        result=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--before", type=Path)
    p.add_argument(
        "--marker-mm", nargs=2, type=float, required=True, metavar=("X", "Y")
    )
    p.add_argument(
        "--model", type=Path, default=Path(S.__file__).with_name("model.json")
    )
    p.add_argument("--policy", choices=S.POLICIES, default="learned")
    p.add_argument("--cold", action="store_true", help="prepare only when needed")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    record = review(
        a.before, a.capture, a.marker_mm, a.model, a.policy, a.pilot, cold=a.cold
    )
    print(save(a.output, canonical(record) + b"\n", a.verify))
    print(record["result"]["decision"], record["result"]["solves"])


if __name__ == "__main__":
    main()
