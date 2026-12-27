"""Exploratory refusal rules on frozen visible-band models. See RELIABILITY_PLAN.md."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import study as s
else:
    import study as s

ROOT = Path(__file__).parent
METHODS = ("shape", "ridge")
RULES = ("base", "strict", "screened", "matched")
WINDOW = "visible"
BASE_SHA256 = "8d1b66e4d48bb61df5f44e1ac334475b4b036318fa1d4d3fe36ced5e2b09ab18"


@dataclass(frozen=True)
class Screen:
    base: float
    strict: float
    matched: float
    labels: frozenset[str]

    def accepts(self, rule, candidate):
        cutoff = self.base if rule == "screened" else getattr(self, rule)
        return candidate["score"] <= cutoff and (
            rule != "screened" or candidate["label"] in self.labels
        )


def screen(predictions):
    """predictions contains (true, proposed, risk) triples from training only."""
    scores = sorted(score for _, _, score in predictions)
    if not scores or min(scores) < 0 or not all(math.isfinite(v) for v in scores):
        raise ValueError("Invalid training risks")
    base = scores[math.ceil(len(scores) * 0.8) - 1]
    strict = scores[math.ceil(len(scores) * 0.4) - 1]
    totals = Counter(k for _, k, _ in predictions)
    hits = Counter(k for a, k, _ in predictions if a == k)
    # Integer comparison makes the inclusive 0.8 boundary exact.
    labels = frozenset(k for k, n in totals.items() if 5 * (hits[k] + 1) >= 4 * (n + 2))
    count = sum(k in labels and score <= base for _, k, score in predictions)
    return Screen(base, strict, scores[count - 1] if count else -1.0, labels)


def calibrate(model):
    """Repeat the parent leave-one-out fits to retain per-class outcomes."""
    observations = {k: [] for k in METHODS}
    for i, r in enumerate(model.records):
        keep = np.arange(len(model.labels)) != i
        train = tuple(v[keep] for v in model.train)
        test = tuple(v[~keep] for v in model.train)
        labels = model.labels[keep]
        result = s.decisions(train, labels, s.fit_ridge(train[1], labels), test)[0]
        for k in METHODS:
            proposed, score = result[k]
            observations[k].append((r.label, s.KNOWN[proposed[0]], float(score[0])))
    rules = {k: screen(observations[k]) for k in METHODS}
    if any(rules[k].base != model.thresholds[k] for k in METHODS):
        raise ValueError("Changed parent calibration")
    return rules


def evaluate(rows, rules):
    output = []
    for row in rows:
        item = dict(actual=row["actual"], category=row["category"])
        for name in METHODS:
            candidate = row[name]
            allowed = [rule for rule in RULES if rules[name].accepts(rule, candidate)]
            if ("base" in allowed) != candidate["accepted"]:
                raise ValueError("Unexpected parent decision")
            item[name] = dict(proposal=candidate["label"], allowed=allowed)
        output.append(item)
    return output


def summarize(rows):
    result = {}
    for kind in sorted({r["category"] for r in rows}):
        cases = [r for r in rows if r["category"] == kind]
        block = dict(groups=len(cases))
        for method in METHODS:
            block[method] = {}
            for rule in RULES:
                accepted = [r for r in cases if rule in r[method]["allowed"]]
                counts = dict(accepted=len(accepted), rejected=len(cases) - len(accepted))
                if kind == "known":
                    correct = sum(r[method]["proposal"] == r["actual"] for r in accepted)
                    counts.update(correct=correct, wrong=len(accepted) - correct)
                block[method][rule] = counts
        result[kind] = block
    return result


def details(rules):
    return {
        m: dict(
            base=round(x.base, 9),
            strict=round(x.strict, 9),
            matched=round(x.matched, 9),
            labels=sorted(x.labels),
        )
        for m, x in rules.items()
    }


def ordinary(records, base):
    data = {r.id: s.resample(r.x, r.y, WINDOW) for r in records}
    folds = []
    measured = []
    for fold in s.FOLDS:
        model = s.fit_fold(records, fold, WINDOW)
        rules = calibrate(model)
        folds.append(dict(fold=fold, thresholds=details(rules)))
        cases = s.cases_for(records, data, model, fold)
        measured.extend(
            evaluate(
                [r for r in cases if r["category"] in ("known", "unknown", "mixture")],
                rules,
            )
        )
    totals = summarize(measured)
    for category, block in totals.items():
        for m in METHODS:
            saved = base["totals"][category][m]
            prior = block[m]["base"]
            if (
                block["groups"] != saved["usable"]
                or prior["accepted"] != saved["accepted"]
                or prior.get("wrong") != saved.get("accepted_wrong")
            ):
                raise ValueError("Original scores changed")
    return dict(totals=totals, folds=folds, known_by_label=by_label(measured))


def by_label(rows):
    result = {}
    for k in s.KNOWN:
        items = [r for r in rows if r["category"] == "known" and r["actual"] == k]
        result[k] = dict(
            test=len(items),
            **{
                m: dict(
                    accepted=sum("screened" in row[m]["allowed"] for row in items),
                    correct=sum(
                        "screened" in row[m]["allowed"] and row[m]["proposal"] == k for row in items
                    ),
                )
                for m in METHODS
            },
        )
    return result


def transfer_model(records):
    test = [r for r in records if r.sensor == "ASD"]
    ids = {r.group for r in test}
    full = [r for r in records if r.sensor == "BECK" and r.label in s.KNOWN]
    train = [r for r in full if r.group not in ids]
    unique = {r.group for r in test if r.label in s.KNOWN} - {r.group for r in full}
    if (len(train), len(test), len(unique)) != (53, 31, 4):
        raise ValueError("Changed transfer groups")
    model = s.Model(train, [s.resample(r.x, r.y, WINDOW) for r in train], WINDOW)
    return model, test, unique


def outside_records(path, records):
    """Run only after the native archive has been verified by study.load."""
    excluded = {r.group for r in records}
    groups = {}
    chosen = []
    with ZipFile(path) as archive:
        for entry in sorted(archive.namelist()):
            if not entry.startswith(s.MINERALS):
                continue
            parts = entry[len(s.MINERALS) :].split("_")
            if (
                parts[0] in s.KNOWN + s.OUTSIDE
                or parts[-1] != "AREF.txt"
                or not re.fullmatch(r"ASD(?:FR|NG|HR)[ab]", parts[-2])
            ):
                continue
            group = s.specimen(parts[1])
            if group in excluded or not re.fullmatch(r"HS[0-9]+", group):
                continue
            old = groups.setdefault(group, (parts[0], entry))
            if old[0] != parts[0]:
                raise ValueError("Conflicting outside label")
        x = next(r.x for r in records if r.sensor == "ASD")
        for group, (label, entry) in groups.items():
            key, name, y = s.read(archive, entry)
            if not name.startswith(label + " "):
                raise ValueError("Unexpected mineral title")
            chosen.append(s.Record(key, name, label, group, "ASD", 0, x, y))
    if len(chosen) != 49 or len({r.label for r in chosen}) != 48:
        raise ValueError("Changed additional outside inventory")
    return chosen


def transfer(path, records):
    model, test, unique = transfer_model(records)
    rules = calibrate(model)
    outside = outside_records(path, records)
    train = {r.group for r in model.records}
    held = test + outside
    if len({r.group for r in held}) != len(held) or any(r.group in train for r in held):
        raise ValueError("Transfer overlap")
    queries = []
    groups = []
    skipped = Counter()
    for r in held:
        x = s.resample(r.x, r.y, WINDOW)
        kind = (
            "known" if r.label in s.KNOWN else "unknown" if r.label in s.OUTSIDE else "additional"
        )
        if x is None:
            skipped[kind] += 1
            continue
        groups.append(dict(category=kind, actual=r.label, group=r.group))
        queries.append(x)
    scores = model.predict(queries)
    if len(scores) != len(groups):
        raise ValueError("Incomplete transfer scores")
    cases = [dict(meta, **score) for meta, score in zip(groups, scores)]
    results = evaluate(cases, rules)
    fresh = [r for r in results if r["category"] == "additional"]
    outside_labels = {
        m: dict(Counter(r["actual"] for r in fresh if "screened" in r[m]["allowed"]))
        for m in METHODS
    }
    return dict(
        train=len(train),
        test=len(held),
        skipped=dict(skipped),
        thresholds=details(rules),
        totals=summarize(results),
        known_by_label=by_label(results),
        unique_known_subset=summarize(evaluate([r for r in cases if r["group"] in unique], rules))[
            "known"
        ],
        additional_labels_accepted=outside_labels,
    )


def run(path):
    raw = (ROOT / "metrics.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Changed parent report")
    base = json.loads(raw)["windows"][WINDOW]
    records = s.load(path)
    return dict(
        format="mineral-reliability-1",
        sourceUrl=s.SOURCE,
        license="CC0 1.0",
        citation=s.CITATION,
        parent_sha256=BASE_SHA256,
        window=WINDOW,
        retrospective=ordinary(records, base),
        transfer=transfer(path, records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--verify", type=Path)
    out.add_argument("--write", type=Path)
    args = parser.parse_args()
    result = run(args.archive)
    data = s.encode(result, pretty=True)
    if args.verify:
        if args.verify.read_bytes() != data:
            raise SystemExit("Reliability metrics changed")
    else:
        s.save(args.write, data)
    print(hashlib.sha256(data).hexdigest())
    for section in ("retrospective", "transfer"):
        totals = result[section]["totals"]
        print(section, {k: v["groups"] for k, v in totals.items()})
        for method in METHODS:
            for rule in RULES:
                row = totals["known"][method][rule]
                other = {k: v[method][rule]["accepted"] for k, v in totals.items() if k != "known"}
                print(method, rule, row["correct"], "right", row["wrong"], "wrong", other)


if __name__ == "__main__":
    main()
