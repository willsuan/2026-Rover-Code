"""Replay both sensor decisions and physical labels for declined-road comparisons."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, seal

from . import drive, gate, planner, rescue, rescue_study as study, results, score


def audit_release(route, origin, review, weights, strict):
    """Recheck the shaft, tire and support vetoes on the chosen timed command."""
    plan = review.proposal
    extra = gate.inspect(route, origin, plan, review.boxes, weights)
    if (
        extra is None
        or extra.shaft < rescue.RETAIN + extra.sampling - 1e-10
        or extra.tire < rescue.RETAIN + extra.sampling - rescue.TIRE_CREDIT - 1e-10
        or not np.allclose(
            [extra.shaft, extra.tire], review.breakdown.min(axis=0), rtol=0, atol=1e-10
        )
        or abs(extra.sampling - review.sampling) > 1e-10
        or plan.support < planner.CFG.min_support
        or extra.demand > planner.BUDGET
        or not rescue.passes(review.breakdown, review.boxes, review.sampling)
        or rescue.strict(review.breakdown, review.sampling) != strict
    ):
        raise ValueError("failed post-selection veto check")


def audit(bank, root, name):
    survey = study.survey_store(bank, root, name)
    screenings = list(survey.read())
    lookup = study.audit_survey(bank, survey.recipe, screenings)
    jobs = study.schedule(screenings)
    trials = study.trial_store(survey, jobs)
    results_by_request = [{} for _ in screenings]
    for i, (row, _) in enumerate(screenings):
        lookup(i)
        if row["index"] != i:
            raise ValueError("screen order")
    decisions = 0
    for (i, source), (entry, arrays) in zip(jobs, trials.read(), strict=True):
        course, _, plans = lookup(i)
        record = entry["record"]
        if entry["road"] != i or entry["source"] != source or record["index"] != i:
            raise ValueError("unmatched intervention")
        raw = {k: v[0] for k, v in arrays.items()}
        score.check_route(*plans[source], record, raw)
        if source == "rescue":
            audit_release(
                course.route,
                raw["origin"],
                plans[source][2],
                bank.setup.residuals,
                screenings[i][0]["search"]["strict"],
            )
        reference = "selected" if source == "selected" else "candidate"
        outcome, n, _ = score.replay(
            trials.recipe, reference, bank.setup, course.route, record, raw
        )
        decisions += n
        summary = record["arms"][drive.previous.METHOD]["summary"]
        results_by_request[i][source] = dict(
            id=f"{name}/{i}",
            outcome=outcome,
            reason=summary["hold_reason"],
            impact=summary["impact"],
            sweep=record["sweep"],
            probe=score.inspect_contact(trials.recipe, record, raw)
            if outcome["strike"]
            else None,
        )
    rows = []
    for i, (screen, _) in enumerate(screenings):
        motions = results_by_request[i]
        choices = screen["choices"]
        if set(motions) != set(choices.values()):
            raise ValueError("different trial coverage")
        rows.append(
            dict(
                id=f"{name}/{i}",
                original=screen["plans"]["candidate"]["reason"],
                search=screen["search"],
                controls={k: motions[v] for k, v in choices.items()},
            )
        )
    return rows, dict(
        screen=survey.inventory()[1],
        trials=trials.inventory()[1],
        simulated=len(jobs),
        checked_decisions=decisions,
    )


def comparison(rows, active, reference):
    study_result = results.compare(active["search"], active[reference])

    # For a non-trigger the two actions are identical. Their paired
    # difference is known to be zero, even though the outcomes are unknown.
    def indicators(policy):
        return {
            k: np.asarray(
                [
                    r["controls"][policy]["outcome"][k] if r["controls"] else False
                    for r in rows
                ],
                dtype=bool,
            )
            for k in results.ENDPOINTS
        }

    study_result["screened_bootstrap"] = paired(
        indicators("search"), indicators(reference), samples=4000, seed=2731
    )
    return study_result


def table(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate screened request")
    triggers = [r for r in rows if r["controls"]]
    labels = {k: [r["controls"][k] for r in triggers] for k in study.POLICIES}
    released = [r for r in triggers if r["search"]["reason"] == "released"]
    effects = []
    for r in released:
        current = r["controls"]["search"]
        previous = r["controls"]["fallback"]
        if (
            previous["outcome"]["declined"] is not True
            or current["outcome"]["declined"]
        ):
            raise ValueError("ineligible incremental departure")
        gaps = np.asarray(current["sweep"]["margins"])
        effects.append(
            dict(
                id=r["id"],
                original=r["original"],
                strict=r["search"]["strict"],
                before=r["controls"]["earlier_if_available"]["outcome"],
                after=current["outcome"],
                shaft_m=float(gaps[:, 0].min()),
                tire_m=float(gaps[:, 1].min()),
                sampling_m=current["sweep"]["sampling"],
            )
        )
    return dict(
        screened=len(rows),
        triggered=len(triggers),
        unchanged_unobserved=len(rows) - len(triggers),
        original_reasons=dict(Counter(r["original"] for r in triggers)),
        dispositions=dict(Counter(r["search"]["reason"] for r in triggers)),
        reruns=sum(r["search"]["candidates"] > 0 for r in triggers),
        arms={name: results.summarize(group) for name, group in labels.items()},
        search_minus={
            name: comparison(rows, labels, name) for name in labels if name != "search"
        },
        incremental=effects,
    )


def verdict(panel, reference):
    diff = panel["search_minus"][reference]
    return not diff["new_strikes"] and all(
        diff[category]["candidate_minus_reference"]["success"]["interval95"][0] > 0.0
        for category in ("bootstrap", "screened_bootstrap")
    )


def run(bank, root, *, pilot=False, progress=None):
    source, blocks, all_rows = {}, {}, []
    for name in study.PILOT if pilot else study.BLOCKS:
        rows, source[name] = audit(bank, root, name)
        blocks[name] = table(rows)
        all_rows.extend(rows)
        if progress:
            progress(name)
    combined = table(all_rows)
    return dict(
        format="swept-rescue-results-1",
        scope="synthetic",
        pilot=pilot,
        sources=source,
        gate=bank.key,
        conditions=blocks,
        combined=combined,
        qualifies=None if pilot else verdict(combined, "fallback"),
        tire_advantage=None if pilot else verdict(combined, "strict"),
        script=digest(Path(__file__).read_bytes()),
        dependencies={
            m.__name__: digest(Path(m.__file__).read_bytes()) for m in (score, results)
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    study.arguments(p)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = (
        canonical(
            run(
                study.Study.open(args),
                args.out,
                pilot=args.pilot,
                progress=lambda name: print(name, flush=True),
            )
        )
        + b"\n"
    )
    if args.verify:
        if data != args.report.read_bytes():
            raise ValueError("changed conditional recovery score")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
