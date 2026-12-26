"""Export all screened requests and physical results on the triggered subset."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_replay.records import parse, seal

from . import (
    drive,
    ledger,
    ledger_export,
    rescue_ledger as audit,
    rescue_study as study,
)


def entries(bank, root, name, sources):
    survey = study.survey_store(bank, root, name)
    screens = list(survey.read())
    jobs = study.schedule(screens)
    trials = study.trial_store(survey, jobs)
    if (
        survey.inventory()[1] != sources["screen"]
        or trials.inventory()[1] != sources["trials"]
    ):
        raise ValueError("different recovery archives")
    outcomes = {}
    for job, (row, _) in zip(jobs, trials.read(), strict=True):
        if job != (row["road"], row["source"]):
            raise ValueError("incorrect road or option")
        outcomes[job] = row["record"]["arms"][drive.previous.METHOD]["summary"]
    for i, (screen, _) in enumerate(screens):
        s = screen["search"]
        row = dict(
            block=name,
            seed=survey.recipe["seed"],
            index=i,
            original_reason=screen["plans"]["candidate"]["reason"],
            decision=s["reason"],
            candidates=s["candidates"],
            geometry_pass=s["geometry_pass"],
            supported=s["supported"],
        )
        for label, source in screen["choices"].items():
            row[label] = ledger_export.status(outcomes[i, source])
        if s["reason"] == "released":
            plan = screen["plans"]["rescue"]
            margins = np.array(plan["sweep"]["margins"]).min(axis=0)
            result = outcomes[i, "rescue"]
            row.update(
                shaft_m=float(margins[0]),
                tire_m=float(margins[1]),
                allowance_m=plan["sweep"]["sampling"],
                support=plan["support"],
                demand_m=plan["demand"],
                end_m=result["end_m"],
                hit_ms=result["impact"]["first_ms"],
            )
        yield row


def check(report, scored):
    for k in ("screened", "triggered", "dispositions", "original_reasons"):
        if report[k] != scored[k]:
            raise ValueError("different screening counts")
    ledger_export.check_counts(dict(counts=report["triggered_counts"]), scored)
    for ref, change in report["search_minus"].items():
        reference = scored["search_minus"][ref]
        ledger_export.check_changes({ref: change["triggered"]}, scored["search_minus"])
        if (
            change["screened"]["difference"]
            != reference["screened_bootstrap"]["candidate_minus_reference"]
        ):
            raise ValueError("different per-screened contrast")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    study.arguments(p)
    p.add_argument("score", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    bank = study.Study.open(args)
    report = parse(args.score.read_bytes())
    if (
        args.pilot
        or report["pilot"]
        or report["format"] != "swept-rescue-results-1"
        or report["gate"] != bank.key
    ):
        raise ValueError("expected the complete frozen study")
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=audit.HEADER, lineterminator="\n")
    writer.writeheader()
    for name in study.BLOCKS:
        writer.writerows(entries(bank, args.out, name, report["sources"][name]))
    data = out.getvalue().encode("ascii")
    result = audit.report(data)
    for name in study.BLOCKS:
        check(result["conditions"][name], report["conditions"][name])
    check(result["combined"], report["combined"])
    path = args.directory / ledger.CSV
    if args.verify:
        if path.read_bytes() != data:
            raise ValueError("changed conditional outcome rows")
    else:
        seal(path, data)
    ledger.publish(args.directory, verify=args.verify, derive=audit.report)
    print(result["csv_sha256"])


if __name__ == "__main__":
    main()
