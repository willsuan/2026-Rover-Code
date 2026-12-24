"""Extra vetoes for two existing same-window inspection decisions."""

from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
import cv2
from grip_depth import pair_review
from rover_replay.records import parse, digest, canonical
from grasp_revisit import recording as R
from . import screen as S

ARMS = tuple(k + tail for tail in ("", "_alternate") for k in S.METHODS)


@dataclass(frozen=True)
class Assessment:
    method: str
    cause: str
    scores: S.Scores | None


def filter_choices(rule, a, b):
    """Return names of previous accepted decisions only, never coordinates."""
    selected = {}
    for tag in S.METHODS:
        first = rule.status(tag, a.scores) if not a.cause else a.cause
        fallback = rule.status(tag, b.scores) if not b.cause else b.cause
        main = a.method if first == "retained" else None
        selected[tag] = main
        selected[tag + "_alternate"] = (
            b.method if first == "veto" and fallback == "retained" else main
        )
    return {k: selected[k] for k in ARMS}


def measure(rule, record, choices):
    initial = choices["adaptive"]
    if initial.frames not in (5, 9):
        raise ValueError("unsupported exposure count")
    other = "current" if initial.frames == 5 else "longer"
    alternate = choices[other]

    def unsupported(issue):
        return Assessment("adaptive", issue, None), Assessment(other, issue, None)

    if not initial.proposed:
        return unsupported("parent_declined")
    pair = record.initial if initial.frames == 5 else record.final
    try:
        evidence = rule.observe(pair)
    except ValueError:
        return unsupported("registration_unavailable")

    def assess(name, inspection):
        if inspection.frames != initial.frames:
            return Assessment(name, "other_window", None)
        if not inspection.proposed:
            return Assessment(name, "parent_declined", None)
        try:
            values = evidence.measure(inspection.choice.pick.chosen)
        except ValueError:
            return Assessment(name, "missing_coverage", None)
        return Assessment(name, "", values)

    return assess("adaptive", initial), assess(other, alternate)


def review(rule, record, choices):
    a, b = measure(rule, record, choices)
    names = filter_choices(rule, a, b)
    if any(
        name is not None
        and (
            not choices[name].proposed
            or not choices["adaptive"].proposed
            or choices[name].frames != choices["adaptive"].frames
        )
        for name in names.values()
    ):
        raise ValueError("changed parent decision")
    return dict(
        adaptive=asdict(a),
        alternate=asdict(b),
        retained=names,
        status={k: a.cause or rule.status(k, a.scores) for k in S.METHODS},
    )


def inspect(path, models, rule):
    source = path / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    arrays = pair_review.read_arrays(path / "frames.npz", spec["sha256"], extended=True)
    record = R.prepare(spec, *arrays)
    choices = R.compare(record, models)
    observed = review(rule, record, choices)
    return dict(
        format="low-inspection-1",
        scope="offline-diagnostic",
        approval=False,
        origin=spec["source"],
        run=spec["run_id"],
        capture=digest(raw),
        models=models.profiles,
        first_ms=record.first_ms,
        last_ms=record.last_ms,
        threshold=rule.key,
        parent={k: R.describe(v) for k, v in choices.items()},
        comparison=observed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("capture", "head", "surface", "models", "threshold", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    models = R.Models.load(a.head, a.surface)
    rule = S.Rule.load(a.models, a.threshold)
    result = inspect(a.capture, models, rule)
    print(
        R.save(a.output, canonical(result) + b"\n", a.verify),
        result["comparison"]["status"],
    )


if __name__ == "__main__":
    main()
