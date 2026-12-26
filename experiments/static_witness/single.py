"""Check one static policy before paying for endpoint localization."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from optical_release.reader import save
from pose_runtime import rotation
from release_reference.observer import withheld
from rover_replay.records import canonical
from servo_witness import tracking as J
from table_witness.measure import Change
from witness_layout import single as optical
from . import evidence as E, rank as R, reader as Y


POLICIES = ("learned", "geometry", "strict_geometry", "strict_learned")


class Static(optical.Single):
    """Defer the selected optical fit until all independent vetoes pass."""

    def __init__(self, *args, previous, policy, models, **kwargs):
        super().__init__(*args, **kwargs)
        self.previous = previous
        self.policy = policy
        self.model = models[policy.removeprefix("strict_")]
        self.gate = dict(reason="prior_hold", score=None)
        self.evidence = None

    def accept(self, j, margin=None):
        candidate = Change(**self.frames[j]["change"])
        if candidate.distance() <= E.IGNORE_MM:
            data = dict(reason="small_correction", correction_mm=candidate.distance())
        else:
            earlier = E.clouds(*self.previous, 9) if self.previous is not None else None
            current = E.clouds(self.cameras, self.depth, 5)
            data = E.measure(earlier, current, candidate)
        self.evidence = data
        self.gate = R.assess(data, self.model)
        # None is the pending optical answer until localization is complete.
        refusal = R.withdraw(None, self.gate, strict=self.policy.startswith("strict_"))
        return refusal if refusal is not None else super().accept(j, margin)


def assess(previous, window, feedback, models, bank, *, policy="learned"):
    if policy not in POLICIES:
        raise ValueError("unknown single registration policy")
    measured, diagnostics = J.check(feedback, window.clock, window.profile.arm)
    status = diagnostics["history"]
    if status["reason"] != "ok":
        return dict(
            decision=withheld(status["reason"]),
            tracking=status,
            evidence=None,
            frames=[],
            solves=0,
            gate=dict(reason="prior_hold", score=None),
        )
    checker = Static(
        *window.inputs,
        measured,
        window.marker,
        window.profile,
        centers=window.centers,
        bank=bank,
        previous=previous,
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


def expected(record, policy="learned"):
    receipt = record["reference"]
    status = receipt["diagnostics"]["history"]
    decision = record["methods"][policy]
    solved = decision["reason"] == "accepted"
    evidence = record["evidence"]
    if evidence is not None:
        evidence = {k: v for k, v in evidence.items() if k != "crop"}
    frames = []
    if status["reason"] == "ok":
        for frame in receipt["original"]["frames"]:
            frames.append(frame if solved else {k: frame[k] for k in ("change", "arm")})
    return dict(
        decision=decision,
        tracking=status,
        evidence=evidence,
        gate=record["gates"][policy.removeprefix("strict_")],
        frames=frames,
        solves=int(solved),
    )


def verify(result, reference, policy="learned"):
    if canonical(result) != canonical(expected(reference, policy)):
        raise ValueError("single static review changed an observation")


def review(before, after, marker, model, policy, pilot=False):
    models, receipt = Y.load_model(model, pilot)
    binding, old, window, feedback = Y.load(before, after, marker)
    bank = rotation.Bank.build(cache=False)
    result = assess(old, window, feedback, models, bank, policy=policy)
    return dict(
        format="static-depth-single-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        method=policy,
        observation_sha256=binding,
        model_sha256=receipt,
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
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("model.json"))
    p.add_argument("--policy", choices=POLICIES, default="learned")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(a.before, a.capture, a.marker_mm, a.model, a.policy, a.pilot)
    print(save(a.output, canonical(result) + b"\n", a.verify))
    print(result["result"]["decision"], result["result"]["solves"])


if __name__ == "__main__":
    main()
