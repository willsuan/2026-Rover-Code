"""Recreate one synthetic requested release without building a data archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from active_grasp import bundles
from rover_replay.records import parse
from . import bias, bias_report, decide, learn, models as M, replay, trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("dev", "matched", "appearance"), required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--goal", type=int, choices=range(len(M.MARKERS)), required=True)
    root = bundles.ROOT.parent
    p.add_argument("--thresholds", type=Path, default=root / "confirmation.json")
    p.add_argument("--offsets", type=Path, default=root / "offsets.json")
    p.add_argument("--policies", type=Path, default=Path(__file__).with_name("weights"))
    p.add_argument(
        "--corrected", action="store_true", help="Include common lift corrections"
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    row, data = trial.generate(a.part, a.index, b, a.pilot)
    obs = M.Observations.from_arrays(**{k: data[k][None] for k in trial.FEATURES})
    goal = M.requested(obs.state)[:, a.goal : a.goal + 1]
    choices = {
        k: int(decide.select(policies, k, obs, goal).item()) for k in replay.DISPLAY
    }
    correction = None
    if a.corrected:
        models, doc, identity = bias.load(a.policies, b.key, a.pilot)
        bias_report.validate(doc, policies)
        choices.update(
            {
                k: int(v.predict(obs).rank(goal).choice(obs.mask).item())
                for k, v in models.items()
            }
        )
        correction = models, identity
    case = (a.part, a.index, a.goal, "requested", row, obs, choices)
    entry = replay.episode(
        a.output, b, policies, a.pilot, case, a.verify, correction=correction
    )
    print(replay.publish(a.output, [entry], a.verify))
    example = parse((a.output / entry["file"]).read_bytes())
    print(entry["id"], example["proposal"]["outcome"])
    for method, result in example["rankings"].items():
        slot = result["selected"]
        if slot is None:
            print(method, "no release decision")
        else:
            rollout = example["rollouts"][slot]
            print(method, slot, rollout["reason"], "error_mm", rollout["error_mm"])


if __name__ == "__main__":
    main()
