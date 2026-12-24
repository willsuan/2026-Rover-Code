"""Compare alternative observed grip sites after a veto. Offline only."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rover_replay.records import canonical, digest, parse
from grip_depth import clearance, placement, pair_review
from grasp_revisit import recording as R
from grip_search import choose as B
from . import landing as L, screen as S

BASELINE = ("color", *L.BOTH)
SEARCH = tuple(k + "_search" for k in S.METHODS)
METHODS = (*BASELINE, *SEARCH)


@dataclass(frozen=True)
class Alternatives:
    original: L.Result
    decisions: dict
    attempts: dict
    counts: dict

    def __post_init__(self):
        parent = self.original.decisions
        if (
            tuple(self.decisions) != METHODS
            or set(self.attempts) != set(S.METHODS)
            or any(self.decisions[k] != parent[k] for k in BASELINE)
        ):
            raise ValueError("inconsistent comparison")
        for k in S.METHODS:
            old = parent[k + "_both"]
            new = self.decisions[k + "_search"]
            tried = self.attempts[k]
            if type(tried) is not int or not 0 <= tried <= 2 * len(B.OFFSETS):
                raise ValueError("candidate count")
            allowed = parent[k].proposed and self.original.veto.get(k, False)
            if (
                new.frames != old.frames
                or (not allowed and (old != new or tried))
                or (
                    allowed
                    and new.proposed
                    and (not tried or new.choice.pick == parent[k].choice.pick)
                )
            ):
                raise ValueError("unavailable or unchanged grip after veto")


def inspect(spec, rgb, z, models, rule, screen):
    first = L.inspect(spec, rgb, z, models, rule, screen)
    decisions = {k: first.decisions[k] for k in BASELINE}
    tries = dict.fromkeys(S.METHODS, 0)
    counts = Counter()
    pending = []
    for k in S.METHODS:
        decisions[k + "_search"] = decisions[k + "_both"]
        if first.decisions[k].proposed and first.veto[k]:
            pending.append(k)
    if not pending:
        return Alternatives(first, decisions, tries, {})
    record = R.prepare(spec, rgb, z)
    parent = first.decisions["first"]
    n = parent.frames
    pair = record.initial if n == 5 else record.final
    points = clearance.cloud(pair)
    seen = screen.observe(pair, rgb[:, :n], z[:, :n])
    for k in pending:
        if not seen.veto(k, parent.choice.pick.chosen):
            raise ValueError("pickup veto replay changed")
    evidence = rule.observe(pair)
    extra = {k: seen.obstacles(k) for k in pending}
    for candidate in B.candidates(pair, record, parent, models, evidence, rule, counts):
        opt = candidate.inspection
        pick = opt.choice.pick
        eligible = []
        for k in pending:
            tries[k] += 1
            try:
                if seen.veto(k, pick.chosen):
                    counts[k + "_veto"] += 1
                    continue
            except ValueError:
                counts[k + "_unsupported"] += 1
                continue
            eligible.append(k)
        if not eligible:
            continue
        background = placement.background(points, pick)
        for k in eligible:
            proposal = L.replan(opt, background, extra[k])
            if not proposal.proposed:
                counts[k + "_placement"] += 1
                continue
            decisions[k + "_search"] = proposal
            pending.remove(k)
        if not pending:
            break
    return Alternatives(first, decisions, tries, dict(counts))


def identity():
    return dict(**L.identity(), sites=digest(Path(__file__).read_bytes()))


def review(path, models, earlier, screen):
    source = path / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    images = pair_review.read_arrays(path / "frames.npz", spec["sha256"], extended=True)
    x = inspect(spec, *images, models, earlier, screen)
    return dict(
        format="observed-sites-1",
        scope="offline-diagnostic",
        approval=False,
        origin=spec["source"],
        run=spec["run_id"],
        capture=digest(raw),
        models=models.profiles,
        first_ms=spec["first_ms"],
        last_ms=spec["now_ms"],
        reader=identity(),
        threshold=screen.key,
        earlier=earlier.key,
        status=x.original.stage,
        parent=x.original.parent,
        veto=x.original.veto,
        attempts=x.attempts,
        cells=x.original.cells,
        counts=x.counts,
        decisions={k: R.describe(d) for k, d in x.decisions.items()},
    )


def main():
    p = L.arguments()
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = review(a.capture, *L.readers(a))
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["status"],
        doc["attempts"],
    )


if __name__ == "__main__":
    main()
