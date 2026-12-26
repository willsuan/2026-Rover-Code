"""Replay selected, sealed placement branches with diagnostic camera packets."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from active_grasp import demo as G
from rover_replay.records import canonical, digest
from static_witness import demo as D

from . import ledger as B, planner as P, reader as R, trial as L


def example(folder, part, expected, env, pilot, policies, conditions, verify):
    index = expected["index"]
    row, _, payloads = L.evaluate(part, index, env, pilot, collect=True)
    if canonical(row) != canonical(expected):
        raise ValueError("different replay from the sealed arm study")
    item = L.fixture(part, index, pilot)
    before = folder / "before"
    plan = row["plan"]
    marker = plan["marker_mm"]
    metadata = dict(row, plan=dict(plan, capture=row["receipt"]))
    prior = D.prior(before, item, metadata, verify)
    initial = R.review(before, marker)
    if canonical(initial["planning"]) != canonical(plan):
        raise ValueError("different standalone planning result")
    branches = {}
    for policy in policies:
        k = plan["choices"][policy]
        if k is None or k in branches:
            continue
        result = row["results"][k]
        branch = dict(
            result=result, transfer_trace=[], impact=[], followup=[], observations={}
        )
        if k in payloads:
            packet, surveys = payloads[k]
            _, choice, _, obs, _, _ = packet
            raw = result["raw"]
            trace, impact = G.replay(item, choice.release, raw["transfer"])
            branch.update(
                transfer_trace=trace, impact=impact, followup=list(obs.followup)
            )
            source = {
                L.T.exposure(key): v["sensor"] for key, v in result["observed"].items()
            }
            replay = dict(
                row,
                observed=surveys,
                sources=source,
                measurements={L.T.S.RAW: raw},
                residual_mm=L.T.residual(surveys),
            )
            for key in conditions:
                if key not in surveys:
                    continue
                record = D.export(
                    folder,
                    k[:12],
                    replay,
                    key,
                    packet,
                    R.MODEL,
                    before,
                    prior,
                    False,
                    verify,
                )
                name = record["capture_folder"]
                whole = R.review(before, marker, after=folder / name)
                if whole["planning_sha256"] != row["planning_sha256"] or canonical(
                    whole["observation"]["result"]
                ) != canonical(result["observed"][key]["answer"]):
                    raise ValueError("different linked packet outcome")
                filename = name + "-review.json"
                branch["observations"][key] = dict(
                    folder=name,
                    review=filename,
                    sha256=B.O.save(
                        folder / filename, canonical(whole) + b"\n", verify
                    ),
                    before_sha256=prior,
                    static_sha256=record["static_sha256"],
                )
        branches[k] = branch
    return dict(
        format="arm-pipeline-example-v1",
        scope="synthetic",
        approval=False,
        part=part,
        index=index,
        pilot=pilot,
        scene=row["scene"],
        record_sha256=digest(canonical(row)),
        before="before",
        before_sha256=prior,
        radius_m=0.005,
        marker_world_mm=marker,
        marker_m=(np.array(L.T.O.I.DESTINATION) + np.r_[marker, 0] * 0.001).tolist(),
        plan=plan,
        included_policies=policies,
        branches=branches,
        pulse_start_ms=L.T.O.I.PUSH_START,
        pulse_duration_ms=L.T.O.I.PUSH_LENGTH,
        **G.frame(item),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    L.T.O.arguments(p)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"), default="matched")
    p.add_argument("--index", type=int, required=True)
    p.add_argument(
        "--policies", nargs="+", choices=P.POLICIES, default=("fixed", "combined")
    )
    p.add_argument("--conditions", nargs="+", choices=L.CASES, default=("nominal",))
    args = p.parse_args()
    if len(set(args.policies)) != len(args.policies) or len(
        set(args.conditions)
    ) != len(args.conditions):
        p.error("duplicate policy or condition")
    cv.setNumThreads(1)
    env = L.Context.load()
    rows, _, _ = B.load(args.root, args.part, args.pilot, env)
    if not 0 <= args.index < len(rows):
        p.error("unavailable arm example")
    result = example(
        args.output,
        args.part,
        rows[args.index],
        env,
        args.pilot,
        args.policies,
        args.conditions,
        args.verify,
    )
    print(
        B.O.save(args.output / "example.json", canonical(result) + b"\n", args.verify)
    )


if __name__ == "__main__":
    main()
