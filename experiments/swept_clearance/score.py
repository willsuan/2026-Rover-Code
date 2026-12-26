"""Regenerate route choices, controller requests and paired arrival scores."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from camera_tracking import audit as decisions, score as tracking
from rover_replay.records import canonical, digest, seal
from single_survey import impact, link_gap
from visual_motion import scene
from visual_motion.reacquire import audit, drive as previous, score as recovery

from . import drive, planner, results


def check_route(plan, evidence, review, row, raw):
    """Require the same departure evidence independently of observed motion."""
    reported = row["arms"][previous.METHOD]["summary"]
    fields = dict(
        declined=plan.held,
        rerouted=plan.changed,
        knots_m=list(plan.knots) if plan.knots is not None else None,
        raised_cells=plan.raised,
        clearance_m=plan.chosen_gap,
        nominal_m=plan.original_gap,
        eligible=plan.eligible,
        candidates=plan.candidates,
        coverage=plan.support,
        demand_m=plan.demand,
    )
    if (
        any(reported[k] != v for k, v in fields.items())
        or (plan.held and reported["hold_reason"] != plan.reason)
        or row["sweep"] != drive.describe(review)
        or row["first"] != digest(evidence["pair"].tobytes())
        or any(not np.array_equal(raw[k], v) for k, v in evidence.items())
        or (not plan.held and not np.array_equal(raw["feedback"][0], raw["origin"]))
    ):
        raise ValueError("changed survey, plan or initial observation")


def replay(recipe, name, setup, route, row, raw):
    method = previous.METHOD
    cfg = planner.CFG if name in drive.SWEPT else setup.settings
    outcome, _, start = tracking.arrival(recipe, method, row, raw, cfg)
    summary = row["arms"][method]["summary"]
    spec = dict(recipe, arm=name, method=drive.method(name, setup.suite))
    release, shift, _ = audit.correction(spec, row, raw, setup.suite.reader)
    goal = audit.TimedGoal(
        decisions.reference(route, summary, cfg.taper), release, shift
    )
    positions, offers, predictions = decisions.replay(
        method,
        None if summary["declined"] else goal,
        raw["origin"],
        gyro=raw["gyro"],
        up=raw["up"],
        commands=raw["commands"],
        images=raw["images"],
        quality=raw["quality"],
        observed=raw["motion"],
        external=None,
        held=summary["first_hold"],
    )
    if (
        not np.array_equal(positions, raw["feedback"])
        or not np.array_equal(goal.used, raw["applied"])
        or len(offers) != summary["original"]["decisions"]
        or len(offers) != len(predictions)
        or scene.identify(offers) != raw["offers"].tobytes().hex()
        or scene.identify(predictions) != raw["predictions"].tobytes().hex()
    ):
        raise ValueError("controller replay disagrees")
    return outcome, len(offers), start


def inspect_contact(recipe, row, raw):
    """Replay post-scoring with true box geometry and measured articulation."""
    case = impact.inspect(recipe, row, raw)
    if case["proxy"]["category"] == "other":
        return dict(first=case["first"], category="other")
    probe = link_gap.compare(recipe, case, raw)
    return dict(
        first=case["first"],
        category=probe["category"],
        parked=probe["parked"],
        striking=probe["striking"],
        overlap_m=probe["gap_m"],
        tip_m=probe["end_m"],
        along_m=probe["along_m"],
        height_m=case["proxy"]["height_m"],
        measured=case["proxy"]["measured"],
        marked=case["proxy"]["marked"],
        cells=case["proxy"]["box_cells"],
    )


def check_block(repo, setup):
    recipe = repo.recipe
    records = {k: [] for k in recipe["arms"]}
    count = 0
    for package, arrays in repo.read():
        i = package["index"]
        if set(package["cases"]) != set(records):
            raise ValueError("missing policy")
        c, opt = previous.S.course(recipe["seed"], recipe["part"], i)
        measured, pair = previous.stereo.parked(c, opt)
        plans = drive.survey(c.route, measured, pair, setup, recipe["arms"])
        # Reconstruct the earlier baseline via its unmodified survey API.
        old, inputs = setup.suite.survey.plan(
            previous.RULE, c.route, measured, pair, setup.settings
        )
        checkpoints = []
        for j, name in enumerate(recipe["arms"]):
            row = package["cases"][name]
            raw = {k: v[j] for k, v in arrays.items()}
            if row["index"] != i or row["reference"] != asdict(c.route):
                raise ValueError("mismatched request")
            check_route(*plans[name], row, raw)
            outcome, calls, start = replay(recipe, name, setup, c.route, row, raw)
            count += calls
            if name in ("prior", "selected"):
                check_route(old, inputs, None, row, raw)
                checkpoints.append(recovery.checkpoints(row, raw, start))
            entry = row["arms"][previous.METHOD]["summary"]
            records[name].append(
                dict(
                    id=f"{recipe['block']}/{i}",
                    outcome=outcome,
                    reason=entry["hold_reason"],
                    impact=entry["impact"],
                    sweep=row["sweep"],
                    probe=inspect_contact(recipe, row, raw)
                    if outcome["strike"]
                    else None,
                )
            )
        if len(checkpoints) != 2 or checkpoints[0] != checkpoints[1]:
            raise ValueError("earlier controls diverged before the returned frame")
    return records, count


def run(out, setup, *, smoke=False, progress=None):
    sources, by_block = {}, {}
    pooled = {name: [] for name in drive.MAIN}
    decisions_checked = 0
    for block in drive.SMOKE if smoke else drive.CONDITIONS:
        repo = drive.store(out, block, setup)
        sources[block] = repo.inventory()[1]
        rows, calls = check_block(repo, setup)
        decisions_checked += calls
        by_block[block] = results.table(rows)
        if block in drive.PRIMARY:
            for k in pooled:
                pooled[k].extend(rows[k])
        if progress:
            progress(block, calls)
    primary = None if smoke else results.table(pooled)
    return dict(
        format="swept-results-1",
        scope="synthetic",
        smoke=smoke,
        primary=primary,
        recommend=None if smoke else results.recommend(primary),
        conditions=by_block,
        checked_decisions=decisions_checked,
        sources=sources,
        scorer=digest(Path(__file__).read_bytes()),
        inspectors={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (impact, link_gap)
        },
        statistics=digest(Path(results.__file__).read_bytes()),
        residuals=setup.key,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("report", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    setup = drive.Setup.open(args)
    data = (
        canonical(
            run(
                args.out,
                setup,
                smoke=args.smoke,
                progress=lambda *a: print(*a, flush=True),
            )
        )
        + b"\n"
    )
    if args.verify:
        if args.report.read_bytes() != data:
            raise ValueError("score changed")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
